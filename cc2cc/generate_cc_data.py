import numpy as np

import pyscf
import pyscf.dft

from cc2cc.utils.helper.chemistry.density_metrics import diff_rho
from cc2cc.utils.helper.runtime.archive import save_npz_atomic as _save_data
from cc2cc.utils.helper.runtime.env_var import DATA_PATH
from cc2cc.utils.reference.reference_cc import cc_reference
from cc2cc.utils.reference.reference_hf import hf_reference
from cc2cc.utils.reference.reference_b3lyp import (
    dft_reference,
    get_dft_input,
)
from cc2cc.utils.reference.reference_vv10 import (
    get_post_dft_vv10_data,
    get_vv10_data,
)
from cc2cc.utils.reference.reference_zmp import (
    _validate_cached_reference,
    complete_zmp_data,
    update_zmp_vv10_gradient,
)


def cc(
    mol: pyscf.gto.Mole,
    grids,
    name,
    args,
    evaluate=False,
    *,
    unrestricted=False,
):
    """Generate CCSD(T) reference data with the explicitly selected spin formalism.

    Evaluation and training archive fields are listed in the README.
    """
    if not unrestricted and mol.spin != 0:
        raise ValueError(
            "Restricted CCSD(T) requires mol.spin == 0; set unrestricted=True."
        )
    if getattr(args, "if_continue", False):
        raise NotImplementedError("B3LYP data continuation is not implemented.")
    if evaluate:
        _generate_evaluation_data(mol, grids, name, args, unrestricted=unrestricted)
    else:
        data_path = DATA_PATH / f"data_{name}.npz"
        cached_data = None
        if data_path.exists():
            with np.load(data_path, allow_pickle=False) as archive:
                cached_data = dict(archive)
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
    data.update(
        get_vv10_data(
            mol, grids, reference["dm1_dft"], data["e_dft"], None, args,
            unrestricted=unrestricted, evaluate=True,
        )
    )
    data.update(
        get_post_dft_vv10_data(
            mol, grids, data, args, unrestricted=unrestricted, evaluate=True
        )
    )
    _save_data(DATA_PATH / f"data_{name}.npz", data)


def _generate_training_data(mol, grids, name, args, *, unrestricted, cached_data=None):
    if cached_data is not None:
        if bool(cached_data.get("zmp_complete", False)):
            _validate_cached_reference(
                mol, grids, name, cached_data, unrestricted=unrestricted
            )
            print(f"SKIP: {name} ZMP data already complete.", flush=True)
        else:
            complete_zmp_data(
                mol, grids, name, args, cached_data, unrestricted=unrestricted
            )
        return

    data_dict, mf = hf_reference(
        mol, grids, name, args, evaluate=False, unrestricted=unrestricted
    )
    data_dict.update(
        cc_reference(mol, grids, mf, evaluate=False, unrestricted=unrestricted)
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
    data_dict["energy_train"] = data_dict["e_cc"] - data_dict["e_dft"]
    data_dict["grad_cc_train"] = data_dict["grad_cc"] - data_dict["grad_dft"]
    print(
        f"{diff_rho(mol, data_dict['dm1_cc'], data_dict['dm1_dft'], grids):.6f} electrons "
        "(CCSD vs DFT)"
    )
    cc_dipole = pyscf.scf.hf.dip_moment(mol=mol, dm=data_dict["dm1_cc"], unit="A.U.")
    dft_dipole = pyscf.scf.hf.dip_moment(mol=mol, dm=data_dict["dm1_dft"], unit="A.U.")
    print(f"{np.linalg.norm(cc_dipole - dft_dipole)} A.U. (CCSD vs DFT)")

    if "tol_cc_grids" in data_dict and "tol_dft_grids" in data_dict:
        data_dict["tol_delta_grids"] = (
            data_dict["tol_cc_grids"] - data_dict["tol_dft_grids"]
        )

    data_dict["zmp_complete"] = False
    _save_data(DATA_PATH / f"data_{name}.npz", data_dict)
    print(f"CACHED: {name} CC/DFT references; ZMP is pending.", flush=True)
    complete_zmp_data(mol, grids, name, args, data_dict, unrestricted=unrestricted)
