"""ZMP inversion and projected analytic baseline gradients."""

import copy
import uuid
import warnings

import numpy as np
import pyscf.dft

from cc2cc.utils.helper.units import AU2KCALMOL
from cc2cc.utils.helper.chemistry.density_metrics import diff_rho, diff_I_value
from cc2cc.utils.helper.runtime.archive import (
    save_npz_atomic,
    update_npz_fields_atomic,
    validate_cached_reference,
    zmp_sidecar_path,
)
from cc2cc.utils.helper.runtime.env_var import DATA_PATH, EDGE_LEN
from cc2cc.utils.reference.reference_b3lyp import get_dft_energy, get_dft_grad
from cc2cc.utils.reference.reference_vv10 import (
    get_post_vv10_data,
    post_vv10_fixed_density_gradient,
)
from cc2cc.utils.zmp.zmp import RZMP, UZMP
from cc2cc.utils.zmp.zmp_constraints import get_zmp_constraint_data
from cc2cc.utils.helper.chemistry.tensor_helper import parallel_einsum

LEVEL_SHIFT = 2
MAX_CYCLE = 2500
RHO_REL_TOL = 1e-2
I_VALUE_REL_TOL = 1e-4
I_VALUE_ABS_TOL = 1e-10
DIIS_SPACE = 256
HARTREE_REL_TOL = 10
NUCLEAR_REL_TOL = 10


def zmp_density_converged(rho_difference, dft_rho_difference, i_value, dft_i_value):
    """Check the ZMP density errors against the generation tolerances."""
    return (
        rho_difference <= RHO_REL_TOL * dft_rho_difference
        or i_value <= I_VALUE_REL_TOL * dft_i_value
        or i_value <= I_VALUE_ABS_TOL
    )


def get_zmp(
    mol,
    dm_tar,
    dm_dft,
    grids,
    max_l=4,
    verbose=0,
    start_l=0,
    max_cycle=MAX_CYCLE,
):
    """Invert a restricted/unrestricted density and print per-stage diagnostics.

    Roll back to the previous stage if both density metrics exceed their
    previous best values. Print a warning if convergence is not achieved.
    """
    if dm_tar is None:
        return None, None
    zmp_class = RZMP if np.ndim(dm_tar) == 2 else UZMP
    mzmp = zmp_class(mol, dm_tar, grids, dftxc=1, xc="b3lyp")
    mzmp.verbose = verbose
    mzmp.max_cycle = max_cycle

    ao = mzmp.ao
    print("Start hatree part...")
    int1e_grids = mol.intor("int1e_grids", grids=grids.coords)
    nuc_grids = np.zeros_like(grids.weights)
    for charge, coord in zip(mol.atom_charges(), mol.atom_coords()):
        distance = np.linalg.norm(grids.coords - coord, axis=1)
        nonzero = distance > 1e-8
        nuc_grids[nonzero] -= charge / distance[nonzero]

    def energy_grids(dm):
        dm_tot = dm if np.ndim(dm) == 2 else np.sum(dm, axis=0)
        rho = mzmp._numint.eval_rho(mol, ao, dm_tot, xctype="LDA")
        hartree = 0.5 * parallel_einsum("pij,ij->p", int1e_grids, dm_tot) * rho
        return hartree, rho * nuc_grids

    hartree_tar, nuc_tar = energy_grids(dm_tar)
    hartree_dft, nuc_dft = energy_grids(dm_dft)
    tar_dipole = mzmp.dip_moment(mol=mol, dm=dm_tar, unit="A.U.")
    dft_dipole = mzmp.dip_moment(mol=mol, dm=dm_dft, unit="A.U.")
    dft_rho_difference = diff_rho(mol, dm_dft, dm_tar, grids)
    dft_i_value = diff_I_value(mol, dm_dft, dm_tar, grids)
    dft_difference_dipole = np.linalg.norm(dft_dipole - tar_dipole)
    best_rho_difference = float("inf")
    best_i_value = float("inf")
    dm = None

    for exponent in range(start_l, max_l + 1):
        previous_mzmp, previous_dm = mzmp.copy(), dm
        mzmp.diis_space = DIIS_SPACE
        mzmp.level_shift = LEVEL_SHIFT**exponent
        print(f"Running ZMP with lambda_ZMP = {2**exponent}")
        mzmp.zscf(2**exponent)
        dm = mzmp.make_rdm1()
        zmp_rho_difference = diff_rho(mol, dm, dm_tar, grids)
        zmp_i_value = diff_I_value(mol, dm, dm_tar, grids)
        zmp_dipole = mzmp.dip_moment(mol=mol, dm=dm, unit="A.U.")
        zmp_difference_dipole = np.linalg.norm(zmp_dipole - tar_dipole)

        hartree, nuclear = energy_grids(dm)
        print("Differences from CCSD target:")
        print(f"{'Metric':<12} | {'Unit':<12} | {'DFT':>12} | {'ZMP':>12}")
        print(f"{'-' * 12}-+-{'-' * 12}-+-{'-' * 12}-+-{'-' * 12}")
        error_zmp_dict = {"Hartree": None, "nuclear": None}
        for label, target, dft_values, zmp_values in (
            ("Hartree", hartree_tar, hartree_dft, hartree),
            ("nuclear", nuc_tar, nuc_dft, nuclear),
        ):
            error_dft = np.dot(np.abs(target - dft_values), grids.weights) * AU2KCALMOL
            error_zmp = np.dot(np.abs(target - zmp_values), grids.weights) * AU2KCALMOL
            error_zmp_dict[label] = error_zmp
            print(
                f"{label:<12} | {'kcal/mol':<12} | "
                f"{error_dft:>12.4f} | "
                f"{error_zmp:>12.4f}"
            )
        for label, unit, dft_value, zmp_value in (
            ("rho diff", "electrons", dft_rho_difference, zmp_rho_difference),
            ("I value", "dimensionless", dft_i_value, zmp_i_value),
            (
                "dipole diff",
                "A.U.",
                dft_difference_dipole,
                zmp_difference_dipole,
            ),
        ):
            print(
                f"{label:<12} | {unit:<12} | {dft_value:>12.3e} | "
                f"{zmp_value:>12.3e}"
            )

        if zmp_rho_difference > best_rho_difference and zmp_i_value > best_i_value:
            warnings.warn(
                "ZMP density did not converge: rho difference and I value both "
                "exceeded their best values; rolling back to "
                f"lambda_ZMP = {2**(exponent - 1)}.",
                RuntimeWarning,
                stacklevel=2,
            )
            return previous_mzmp, previous_dm
        best_rho_difference = min(best_rho_difference, zmp_rho_difference)
        best_i_value = min(best_i_value, zmp_i_value)

        if (
            exponent > 12
            and zmp_density_converged(
                zmp_rho_difference, dft_rho_difference, zmp_i_value, dft_i_value
            )
            and (
                error_zmp_dict.get("Hartree") is not None
                and error_zmp_dict.get("Hartree") < HARTREE_REL_TOL
            )
            and (
                error_zmp_dict.get("nuclear") is not None
                and error_zmp_dict.get("nuclear") < NUCLEAR_REL_TOL
            )
        ):
            print(
                f"ZMP density converged at lambda_ZMP = {2**exponent}: "
                f"rho diff = {zmp_rho_difference:.3e}, I value = {zmp_i_value:.3e}",
            )
            return mzmp, dm

    print("ZMP density did not converge within the allowed exponent range.")
    return mzmp, dm


def zmp_baseline_gradient(mf, dm_zmp):
    """Analytic baseline gradient at a supplied ZMP determinant, in Hartree/Bohr.

    Use the baseline occupied Fock block for the energy-weighted density,
    excluding response along rebuilt ZMP solutions. The learned correction
    must supply its own explicit, Pulay, and grid contributions.

    Pass the same SCF object used for the baseline energy so its integral
    approximation and native gradient agree, including DF auxiliary response.
    """
    overlap = mf.get_ovlp()
    density_energy, coeff = mf.eig(-overlap @ dm_zmp @ overlap, overlap)
    occ = mf.get_occ(density_energy, coeff)
    fock = mf.get_hcore() + mf.get_veff(mf.mol, dm_zmp)
    energy = np.zeros_like(occ)
    restricted = dm_zmp.ndim == 2
    spin_coeffs = (coeff,) if restricted else coeff
    spin_occs = (occ,) if restricted else occ
    spin_focks = (fock,) if restricted else fock
    spin_energies = (energy,) if restricted else energy
    for c, n, f, e in zip(spin_coeffs, spin_occs, spin_focks, spin_energies):
        occupied = n > 0
        c_occ = c[:, occupied]
        # Semicanonicalization gives W = P F P / occupation without inversion energies.
        e[occupied], rotation = np.linalg.eigh(c_occ.conj().T @ f @ c_occ)
        c[:, occupied] = c_occ @ rotation
    grad = mf.nuc_grad_method()
    grad.grid_response = True
    return grad.kernel(mo_energy=energy, mo_coeff=coeff, mo_occ=occ)


def update_zmp_vv10_gradient(mol, grids, name, *, unrestricted):
    """Refresh the ZMP+VV10 gradient label in an existing training archive."""
    data_path = DATA_PATH / f"data_{name}.npz"
    if not data_path.is_file():
        raise ValueError(f"{name}: no existing training archive to update.")
    with np.load(data_path, allow_pickle=False) as archive:
        data = dict(archive)

    if not bool(data.get("zmp_complete", False)):
        raise ValueError(
            f"{name}: ZMP data is incomplete; cannot update VV10 gradient."
        )
    if (
        str(data["mol"]) != mol.tostring(format="xyz")
        or int(data["charge"]) != mol.charge
        or int(data["spin"]) != mol.spin
        or bool(data["unrestricted"]) != unrestricted
    ):
        raise ValueError(f"{name}: cached archive molecule or spin treatment differs.")
    for key in ("coords", "weights"):
        if key not in data:
            raise ValueError(f"{name}: cached archive is missing {key}.")
        saved = data[key]
        current = getattr(grids, key)
        if saved.shape != current.shape or not np.allclose(
            saved, current, rtol=0, atol=1e-12
        ):
            raise ValueError(f"{name}: cached {key} differ; use the original grid.")
    for key in ("dm1_zmp", "grad_zmp"):
        if key not in data:
            raise ValueError(f"{name}: cached archive is missing {key}.")

    vv10_gradient = np.zeros_like(data["grad_zmp"])
    if mol.natm > 1:
        vv10_gradient = post_vv10_fixed_density_gradient(mol, grids, data["dm1_zmp"])
    data["grad_post_vv10_zmp"] = data["grad_zmp"] + vv10_gradient
    save_npz_atomic(data_path, data)
    print(f"UPDATED: {name} ZMP+VV10 gradient label.", flush=True)


def backfill_zmp_constraints(mol, grids, name, args, *, unrestricted):
    """Generate requested constraints from an existing completed ZMP reference."""
    if args.zmp_response_vv10 and not args.zmp_observable_response:
        raise ValueError("--zmp_response_vv10 requires --zmp_observable_response true.")
    if not (
        args.zmp_feature_ov or args.zmp_observable_response
        or args.zmp_constraint_metadata
    ):
        print(f"SKIP: {name} no ZMP constraints requested.", flush=True)
        return

    path = DATA_PATH / f"data_{name}.npz"
    if not path.is_file():
        raise ValueError(f"{name}: no training archive to continue.")
    source_stat = path.stat()
    with np.load(path, allow_pickle=False) as data:
        validate_cached_reference(mol, grids, name, data, unrestricted=unrestricted)
        if not bool(data.get("zmp_complete", False)):
            raise ValueError(
                f"{name}: ZMP data is incomplete; cannot backfill constraints."
            )
        required = (
            "dm1_hf", "dm1_zmp", "dm1_cc", "zmp_constraint_grid_level",
            "zmp_constraint_cube_type", "zmp_constraint_cube_size",
            "zmp_constraint_edge_len", "zmp_constraint_input_level",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"{name}: missing ZMP backfill fields {missing}.")
        if (
            int(data["zmp_constraint_grid_level"]) != grids.level
            or str(data["zmp_constraint_cube_type"]) != grids.cube_type
            or int(data["zmp_constraint_cube_size"]) != grids.cube_size
            or int(data["zmp_constraint_input_level"]) != grids.input_level
            or not np.isclose(
                float(data["zmp_constraint_edge_len"]), EDGE_LEN, rtol=0, atol=1e-15
            )
        ):
            raise ValueError(f"{name}: saved ZMP grid layout differs from the current run.")

        nspin = 2 if unrestricted else 1
        has_response = any(
            key.startswith(("zmp_observable_", "zmp_potential_feature_file_s"))
            for key in data.files
        )
        effective = copy.copy(args)
        effective.zmp_observable_response |= has_response
        if has_response and not args.zmp_observable_response:
            effective.zmp_response_vv10 = bool(data["zmp_constraint_baseline_vv10"])
            effective.zmp_response_gap_floor = float(data["zmp_response_gap_floor"])

        required_keys = [
            "zmp_constraint_mo_coeff", "zmp_constraint_mo_occ",
            "zmp_constraint_baseline_vv10",
        ]
        if effective.zmp_observable_response:
            required_keys.extend((
                "zmp_observable_reference", "zmp_observable_target",
                "zmp_response_projection_rcond",
            ))
        for spin in range(nspin):
            required_keys.append(f"zmp_fock_ov_s{spin}")
            if effective.zmp_observable_response:
                required_keys.extend((
                    f"zmp_potential_ov_s{spin}",
                    f"zmp_observable_response_s{spin}",
                    f"zmp_baseline_potential_coeff_s{spin}",
                ))
            if effective.zmp_feature_ov:
                required_keys.append(f"zmp_feature_ov_file_s{spin}")
        complete = all(key in data for key in required_keys)
        if complete:
            complete = all(
                zmp_sidecar_path(DATA_PATH, data[key]).is_file()
                for key in required_keys
                if key.startswith("zmp_feature_ov_file_s")
            )
        if complete and effective.zmp_observable_response:
            complete = (
                "zmp_constraint_baseline_vv10" in data
                and bool(data["zmp_constraint_baseline_vv10"]) == effective.zmp_response_vv10
                and "zmp_response_gap_floor" in data
                and float(data["zmp_response_gap_floor"]) == effective.zmp_response_gap_floor
            )
        if complete:
            print(f"SKIP: {name} requested ZMP constraints already exist.", flush=True)
            return

        mf_class = pyscf.dft.UKS if unrestricted else pyscf.dft.RKS
        mf = mf_class(mol, xc="b3lyp")
        mf.initialize_grids(mol, data["dm1_hf"])
        prefix = DATA_PATH / f"data_{name}_zmp_{uuid.uuid4().hex}"
        sidecars = [
            prefix.parent / "zmp_sidecars" / (prefix.name + f"_feature_ov_s{spin}.npy")
            for spin in range(nspin) if effective.zmp_feature_ov
        ]
        committed = False
        try:
            fields = get_zmp_constraint_data(
                mf, grids, data["dm1_zmp"], data["dm1_cc"], prefix, effective
            )
            stale_paths = [
                key for key in data.files if key not in fields
                and key.startswith(("zmp_potential_feature_file_s", "zmp_feature_ov_file_s"))
            ]
            update_npz_fields_atomic(
                path, fields, expected_stat=source_stat, drop_keys=stale_paths
            )
            committed = True
        finally:
            if not committed:
                for sidecar in sidecars:
                    sidecar.unlink(missing_ok=True)
                    sidecar.with_name(sidecar.name + ".partial").unlink(missing_ok=True)
    print(f"UPDATED: {name} ZMP constraints.", flush=True)


def complete_zmp_data(mol, grids, name, args, data, *, unrestricted):
    """Append ZMP data to cached CC/DFT and B3LYP-VV10 reference labels."""
    validate_cached_reference(mol, grids, name, data, unrestricted=unrestricted)
    required_vv10 = (
        "e_scf_vv10",
        "dm1_scf_vv10",
        "exc_scf_vv10_grid",
        "rho_cube_scf_vv10",
        "tol_scf_vv10_grids",
        "grad_scf_vv10",
        "grad2force_scf_vv10",
        "grid_weight_response_scf_vv10",
        "e_post_vv10",
        "exc_post_vv10_grid",
        "grad_post_vv10",
    )
    missing = [key for key in required_vv10 if key not in data]
    if missing:
        raise ValueError(f"{name}: missing B3LYP VV10 reference fields: {missing}.")

    print(f"Using cached CC/DFT references for {name}; completing ZMP.", flush=True)
    dm1_cc, dm1_dft = data["dm1_cc"], data["dm1_dft"]
    mzmp, dm1_zmp = get_zmp(mol, dm1_cc, dm1_dft, grids, max_l=20)

    dft_rho_difference = diff_rho(mol, dm1_dft, dm1_cc, grids)
    zmp_rho_difference = diff_rho(mol, dm1_zmp, dm1_cc, grids)
    dft_i_value = diff_I_value(mol, dm1_dft, dm1_cc, grids)
    zmp_i_value = diff_I_value(mol, dm1_zmp, dm1_cc, grids)
    print(
        "Final ZMP density check: "
        f"rho diff = {zmp_rho_difference:.3e} (DFT = {dft_rho_difference:.3e}), "
        f"I value = {zmp_i_value:.3e} (DFT = {dft_i_value:.3e})."
    )
    if not zmp_density_converged(
        zmp_rho_difference, dft_rho_difference, zmp_i_value, dft_i_value
    ):
        warnings.warn(
            f"{name}: final ZMP density does not meet the density-error criteria; "
            "continuing with this density.",
            RuntimeWarning,
            stacklevel=2,
        )

    dft_class = pyscf.dft.UKS if unrestricted else pyscf.dft.RKS
    # Match the exact Coulomb and exchange integrals used by the grid labels.
    mdft = dft_class(mol, xc="b3lyp")
    # Reproduce the original SCF grid pruning from its HF initial guess.
    mdft.initialize_grids(mol, data["dm1_hf"])
    e_zmp = mdft.energy_tot(dm1_zmp)
    zmp_energy = get_dft_energy(
        mol, grids, mzmp.mo_coeff, dm1_zmp, unrestricted=unrestricted
    )
    data.update({key.replace("dft", "zmp"): value for key, value in zmp_energy.items()})
    zmp_mapping = get_dft_grad(mol, grids, dm1_zmp, unrestricted=unrestricted)
    data.update(
        {
            key.replace("dft", "zmp") if "dft" in key else key + "_zmp": value
            for key, value in zmp_mapping.items()
        }
    )
    data["tol_delta_zmp_grids"] = data["tol_cc_grids"] - data["tol_zmp_grids"]
    data["grad_zmp"] = zmp_baseline_gradient(mdft, dm1_zmp)
    data["e_zmp"] = e_zmp
    data["dm1_zmp"] = dm1_zmp
    data["energy_train"] = data["e_cc"] - e_zmp
    error_zmp = (
        np.sum(data["tol_delta_zmp_grids"] * grids.weights) - data["energy_train"]
    )
    print(f"Error ZMP (kcal/mol): {AU2KCALMOL * error_zmp}")
    zmp_vv10_data = get_post_vv10_data(
        mol,
        grids,
        dm1_zmp,
        e_zmp,
        unrestricted=unrestricted,
    )
    print("Energy relative to B3LYP total (kcal/mol):")
    print("  B3LYP baseline:                      0.0")
    print(
        "  Post-DFT VV10: "
        f"{(zmp_vv10_data['e_post_vv10'] - e_zmp) * AU2KCALMOL:>16.8f}"
    )
    zmp_vv10_data = {f"{key}_zmp": value for key, value in zmp_vv10_data.items()}
    zmp_vv10_data["grad_post_vv10_zmp"] += data["grad_zmp"]
    data.update(zmp_vv10_data)
    data.update(
        get_zmp_constraint_data(
            mdft, grids, dm1_zmp, dm1_cc, DATA_PATH / f"data_{name}_zmp", args
        )
    )
    data["zmp_complete"] = True
    save_npz_atomic(DATA_PATH / f"data_{name}.npz", data)


if __name__ == "__main__":
    raise RuntimeError("This module is not intended to be run as a script.")
