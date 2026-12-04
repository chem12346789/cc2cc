import numpy as np

import pyscf
import pyscf.dft

from cc2cc.utils.helper.chemistry.density_metrics import diff_rho
from cc2cc.utils.helper.units import AU2KCALMOL
from cc2cc.utils.helper.runtime.archive import save_npz_atomic as _save_data
from cc2cc.utils.helper.runtime.archive import validate_cached_reference
from cc2cc.utils.helper.runtime.env_var import DATA_PATH
from cc2cc.utils.reference.reference_cc import cc_reference
from cc2cc.utils.reference.reference_hf import hf_reference
from cc2cc.utils.reference.reference_b3lyp import (
    add_b3lyp_vv10_data,
    converged_b3lyp,
    dft_reference,
    finite_difference_gradient,
    get_dft_input,
)
from cc2cc.utils.reference.reference_vv10 import (
    check_post_vv10_gradient,
    eval_nlc_exc_density,
    get_post_vv10_data,
    post_vv10_fixed_density_gradient,
    get_scf_vv10_data,
)
from cc2cc.utils.reference.reference_zmp import complete_zmp_data


def _run_post_vv10_gradient_check(mol, grids, dm_dft, args, *, unrestricted):
    if not args.check_post_vv10_gradient:
        return
    dm_tot = dm_dft if dm_dft.ndim == 2 else dm_dft.sum(axis=0)

    def energy(displaced):
        displaced_grids = grids.copy().reset(displaced)
        displaced_grids.build(with_non0tab=False, sort_grids=False)
        exc = eval_nlc_exc_density(displaced, displaced_grids, dm_tot)
        return np.dot(exc, displaced_grids.weights)

    analytical = post_vv10_fixed_density_gradient(mol, grids, dm_dft)
    numerical = finite_difference_gradient(mol, energy, 1e-3)
    grad_error = np.max(np.abs(analytical - numerical))
    print(
        "Post-DFT VV10 fixed-density analytical/FD gradient max difference "
        f"(Hartree/Bohr): {grad_error:.12e}"
    )
    mf = converged_b3lyp(mol, dm0=dm_dft, unrestricted=unrestricted)
    check_post_vv10_gradient(mf, grids, args.grid_level, unrestricted=unrestricted)


def cc(
    mol: pyscf.gto.Mole,
    grids,
    name,
    args,
    evaluate=False,
    *,
    unrestricted=False,
    cached_data=None,
):
    """Generate CCSD(T) reference data with the explicitly selected spin formalism.

    Evaluation and training archive fields are listed in the README.
    """
    if not unrestricted and mol.spin != 0:
        raise ValueError(
            "Restricted CCSD(T) requires mol.spin == 0; set unrestricted=True."
        )
    if evaluate:
        _generate_evaluation_data(mol, grids, name, args, unrestricted=unrestricted)
    else:
        _generate_training_data(
            mol, grids, name, args, unrestricted=unrestricted, cached_data=cached_data
        )


def _generate_evaluation_data(mol, grids, name, args, *, unrestricted):
    data, mf = hf_reference(
        mol, grids, name, args, evaluate=True, unrestricted=unrestricted
    )
    data.update(cc_reference(mol, grids, mf, evaluate=True, unrestricted=unrestricted))
    reference = dft_reference(
        mol,
        grids,
        mf,
        args,
        evaluate=True,
        unrestricted=unrestricted,
    )
    data.update(reference)
    data["energy_train"] = data["e_cc"] - data["e_dft"]
    data.update(
        get_dft_input(mol, grids, reference["dm1_dft"], unrestricted=unrestricted)
    )
    scf_vv10_data = get_scf_vv10_data(
        mol,
        grids,
        data["dm1_dft"],
        args,
        unrestricted=unrestricted,
        evaluate=True,
    )
    print("Energy relative to B3LYP total (kcal/mol):")
    print("  B3LYP baseline:                      0.0")
    print(
        "  Self-consistent SCF-VV10: "
        f"{(scf_vv10_data['e_scf_vv10'] - data['e_dft']) * AU2KCALMOL:>16.8f}"
    )
    data.update(scf_vv10_data)
    data.update(
        get_post_vv10_data(
            mol,
            grids,
            data["dm1_dft"],
            data["e_dft"],
            unrestricted=unrestricted,
            compute_gradient=False,
        )
    )
    _save_data(DATA_PATH / f"data_{name}.npz", data)


def _generate_training_data(mol, grids, name, args, *, unrestricted, cached_data=None):
    if cached_data is not None:
        validate_cached_reference(
            mol, grids, name, cached_data, unrestricted=unrestricted
        )
        _run_post_vv10_gradient_check(
            mol, grids, cached_data["dm1_dft"], args, unrestricted=unrestricted
        )
        if bool(cached_data.get("zmp_complete", False)):
            print(f"SKIP: {name} ZMP data already complete.", flush=True)
            return
        data_dict = cached_data
    else:
        data_dict, mf = hf_reference(
            mol, grids, name, args, evaluate=False, unrestricted=unrestricted
        )
        reference = dft_reference(
            mol,
            grids,
            mf,
            args,
            evaluate=False,
            unrestricted=unrestricted,
        )
        data_dict.update(reference)
        add_b3lyp_vv10_data(mol, grids, data_dict, args, unrestricted=unrestricted)
        data_dict.update(
            cc_reference(mol, grids, mf, evaluate=False, unrestricted=unrestricted)
        )
        data_dict["energy_train"] = data_dict["e_cc"] - data_dict["e_dft"]
        data_dict["grad_cc_train"] = data_dict["grad_cc"] - data_dict["grad_dft"]

        if "tol_cc_grids" in data_dict and "tol_dft_grids" in data_dict:
            data_dict["tol_delta_grids"] = (
                data_dict["tol_cc_grids"] - data_dict["tol_dft_grids"]
            )

        _save_data(DATA_PATH / f"data_{name}.npz", data_dict)
        print(f"CACHED: {name} CC/DFT/VV10 references; ZMP is pending.", flush=True)
        data_dict["zmp_complete"] = False
        _save_data(DATA_PATH / f"data_{name}.npz", data_dict)

    print(f"CACHED: {name} CC/DFT/VV10 references; ZMP is pending.", flush=True)
    complete_zmp_data(mol, grids, name, args, data_dict, unrestricted=unrestricted)
