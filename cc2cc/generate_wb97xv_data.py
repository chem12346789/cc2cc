"""wB97X-V supplements sharing existing CC and fixed-ZMP reference data."""

from __future__ import annotations

import numpy as np
import pyscf.dft

from cc2cc.utils.helper.runtime.archive import save_npz_atomic
from cc2cc.utils.helper.runtime.env_var import DATA_PATH
from cc2cc.utils.reference.reference_b3lyp import (
    get_dft_energy,
    get_dft_grad,
    get_dft_input,
)
from cc2cc.utils.reference.reference_zmp import zmp_baseline_gradient
from cc2cc.utils.zmp.zmp_constraints import get_zmp_constraint_data


def generate_wb97xv_data(mol, grids, name, args, *, evaluate=False, unrestricted):
    """Write a separate wB97X-V supplement without rerunning CC or ZMP inversion."""
    source_path = DATA_PATH / f"data_{name}.npz"
    output_path = DATA_PATH / f"data_{name}_wb97x_v.npz"
    if args.zmp_response_vv10:
        raise ValueError("wb97x_v includes built-in VV10; do not set --zmp_response_vv10.")
    if grids.input_level != 4 or getattr(grids, "feature_xc", None) != "wb97x_v":
        raise ValueError("wb97x_v generation requires grids with feature_xc='wb97x_v' and input_level=4.")
    if args.if_continue and output_path.exists():
        print(f"SKIP: {output_path.name} already exists.")
        return
    if not source_path.is_file():
        raise ValueError(f"wb97x_v generation requires the reference archive {source_path}.")

    with np.load(source_path, allow_pickle=False) as reference:
        if (
            str(reference["mol"]) != mol.tostring(format="xyz")
            or int(reference["charge"]) != mol.charge
            or int(reference["spin"]) != mol.spin
        ):
            raise ValueError(f"{name}: molecule differs from the reference archive.")
        for key in ("coords", "weights"):
            saved = reference[key]
            current = getattr(grids, key)
            if saved.shape != current.shape or not np.allclose(
                saved, current, rtol=0, atol=1e-12
            ):
                raise ValueError(f"{name}: saved {key} differ; use the original grid.")
        if not evaluate:
            if not bool(reference.get("zmp_complete", True)):
                raise ValueError(f"{name}: reference archive ZMP data is incomplete.")
            required = ("dm1_zmp", "dm1_cc", "tol_cc_grids", "grad_cc")
            missing = [key for key in required if key not in reference]
            if missing:
                raise ValueError(f"{name}: reference archive missing {missing}.")

        mf_class = pyscf.dft.UKS if unrestricted else pyscf.dft.RKS
        mf = mf_class(mol, xc="wb97x_v")
        mf.grids = grids
        mf.nlcgrids = grids
        mf.conv_tol = 1e-12
        # Built-in VV10 quadrature has an ~1e-7 orbital-gradient floor (cf. reference_vv10.py).
        mf.conv_tol_grad = 1e-6
        mf.max_cycle = 200
        mf.verbose = 4
        mf.kernel(reference["dm1_dft"])
        if not mf.converged:
            mf.level_shift = 1.0
            mf.kernel(reference["dm1_dft"])
            if not mf.converged:
                raise RuntimeError(f"{name}: wb97x_v SCF did not converge.")

        dm_dft = mf.make_rdm1(ao_repr=True)
        e_dft = float(mf.e_tot)
        data = {
            "source_archive": source_path.name,
            "baseline_xc": "wb97x_v",
            "mol": mol.tostring(format="xyz"),
            "basis": args.basis,
            "charge": mol.charge,
            "spin": mol.spin,
            "unrestricted": unrestricted,
            "coords": grids.coords,
            "weights": grids.weights,
            "grid_atom_indices": grids.atm_idx,
            "e_cc": reference["e_cc"],
            "e_dft": e_dft,
            "dm1_dft": dm_dft,
            "energy_train": reference["e_cc"] - e_dft,
        }
        if evaluate:
            data["rho_cube_dft"] = get_dft_input(
                mol, grids, dm_dft, unrestricted=unrestricted, ni=mf._numint,
            )["rho_cube_dft"]
        else:
            dft_grid = get_dft_energy(
                mol, grids, mf.mo_coeff, dm_dft, unrestricted=unrestricted, xc="wb97x_v",
            )
            data.update(dft_grid)
            data["tol_delta_grids"] = (
                reference["tol_cc_grids"] - dft_grid["tol_dft_grids"]
            )
            mappings = get_dft_grad(mol, grids, dm_dft, unrestricted=unrestricted)
            data.update(mappings)
            if mol.natm == 1:
                data["grad_dft"] = np.zeros((mol.natm, 3), dtype=np.float64)
            else:
                grad = mf.nuc_grad_method()
                grad.grid_response = True
                data["grad_dft"] = grad.kernel()
            data["grad_cc"] = reference["grad_cc"]
            data["grad_cc_train"] = data["grad_cc"] - data["grad_dft"]

            # Keep the ZMP inversion density fixed to isolate the baseline change.
            dm_zmp = reference["dm1_zmp"]
            overlap = mf.get_ovlp()
            _, coeff_zmp = mf.eig(-overlap @ dm_zmp @ overlap, overlap)
            zmp_grid = get_dft_energy(
                mol, grids, coeff_zmp, dm_zmp, unrestricted=unrestricted, xc="wb97x_v",
            )
            data.update({
                key.replace("_dft", "_zmp"): val for key, val in zmp_grid.items()
            })
            zmp_mapping = get_dft_grad(mol, grids, dm_zmp, unrestricted=unrestricted)
            data.update({
                key.replace("_dft", "_zmp") if "_dft" in key else f"{key}_zmp": val
                for key, val in zmp_mapping.items()
            })
            data["dm1_zmp"] = dm_zmp
            data["dm1_cc"] = reference["dm1_cc"]
            data["e_zmp"] = float(mf.energy_tot(dm_zmp))
            data["energy_train"] = reference["e_cc"] - data["e_zmp"]
            data["tol_delta_zmp_grids"] = (
                reference["tol_cc_grids"] - zmp_grid["tol_dft_grids"]
            )
            if mol.natm == 1:
                data["grad_zmp"] = np.zeros((mol.natm, 3), dtype=np.float64)
            else:
                data["grad_zmp"] = zmp_baseline_gradient(mf, dm_zmp)
            data["zmp_complete"] = True
            data.update(
                get_zmp_constraint_data(
                    mf,
                    grids,
                    dm_zmp,
                    reference["dm1_cc"],
                    DATA_PATH / f"data_{name}_wb97x_v_zmp",
                    args,
                )
            )

    save_npz_atomic(output_path, data)
    print(f"SAVED: {output_path.name}")
