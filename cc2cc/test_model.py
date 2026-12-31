"""Test restricted and unrestricted Kohn-Sham models."""

import timeit
import numpy as np
import dftd3.pyscf as disp
import torch

try:
    import cupy as cp
except Exception:  # pragma: no cover
    cp = None

import pyscf
import pyscf.dft

from cc2cc.utils.helper.chemistry.density_metrics import diff_rho
from cc2cc.utils.helper.runtime.env_var import DATA_PATH
from cc2cc.utils.helper.units import AU2KCALMOL
from cc2cc.utils.helper.workflow.run_helpers import (
    compute_post_scf_vv10,
    load_post_scf_density,
    load_post_scf_vv10,
)
from cc2cc.utils.reference.test_data_dft import TestDataDFT

pyscf.lib.logger.TIMER_LEVEL = 4
VERBOSE = 4


def validate_model(
    mol,
    name,
    modeldict,
    data_record,
    args,
    *,
    unrestricted: bool,
):
    """Test the model with the requested Kohn-Sham spin treatment."""
    # 2.0 Prepare
    time_ai_start = timeit.default_timer()
    test_mode = getattr(args, "test_mode", "scf")
    post_scf = test_mode != "scf"
    scf_vv10 = args.baseline == f"{modeldict.baseline}-vv10"
    post_model_vv10 = args.baseline == "b3lyp-nl" and modeldict.baseline == "b3lyp"
    if post_scf and args.if_grad:
        raise ValueError("Post-SCF density modes do not support nuclear gradients.")
    if post_model_vv10 and (post_scf or args.if_grad or args.max_cycle <= 0):
        raise ValueError("b3lyp-nl requires model SCF iterations without gradients.")
    if args.baseline is not None and not (scf_vv10 or post_model_vv10):
        raise ValueError("VV10 baseline must match the checkpoint baseline.")
    scf_class = pyscf.dft.UKS if unrestricted else pyscf.dft.RKS
    method = "UKS" if unrestricted else "RKS"
    if torch.cuda.is_available() and args.device == "cuda" and not args.cpu:
        from cc2cc.utils.GridsGPU import GridGPU as Grid
        from cc2cc.utils.modelscf_gpu import get_veff_modified_gpu

        print("Use GPU for DFT calculation.")
        use_gpu = True
        mdft = scf_class(mol).to_gpu().density_fit(
            auxbasis="def2-universal-jkfit", only_dfj=True
        )
        get_veff_modified_gpu(
            mdft, modeldict, args.max_memory_gpu, unrestricted=unrestricted
        )
    else:
        from cc2cc.utils.Grids import GridCPU as Grid
        from cc2cc.utils.modelscf import get_veff_modified

        print("Use CPU for DFT calculation.")
        use_gpu = False
        mdft = scf_class(mol).density_fit(
            auxbasis="def2-universal-jkfit", only_dfj=True
        )
        get_veff_modified(mdft, modeldict, unrestricted=unrestricted)

    mdft.xc = modeldict.baseline
    if scf_vv10 or test_mode in (
        "post-b3lyp-nl",
        "post-b3lyp-vv10",
    ):
        mdft.nlc = "vv10"

    mdft.grids = Grid(
        mol,
        args.grid_level,
        input_level=modeldict.input_level,
        cube_type=modeldict.cube_type,
        cube_size=modeldict.cube_size,
        prune=getattr(args, "grid_prune", "none"),
        feature_xc=modeldict.baseline,
    )
    mol.stdout = mdft.stdout

    mdft.verbose = VERBOSE
    mdft.mol.verbose = VERBOSE
    mdft.conv_tol = args.conv_tol
    mdft.conv_tol_grad = args.conv_tol_grad

    if post_scf:
        dm1_scf = load_post_scf_density(
            mol, name, test_mode, grid_level=args.grid_level, use_gpu=use_gpu,
            unrestricted=unrestricted,
        )
        if use_gpu:
            dm1_scf = cp.asarray(dm1_scf)
        if test_mode == "post-b3lyp-nl":
            mdft.initialize_grids(mol, dm1_scf)
            enlc = load_post_scf_vv10(
                mdft, name, dm1_scf, unrestricted=unrestricted,
            )
            mdft.nlc = ""
            e_scf = mdft.energy_tot(dm=dm1_scf) + enlc
        else:
            e_scf = mdft.energy_tot(dm=dm1_scf)
    else:
        if args.max_cycle == -1:
            mdft.max_cycle = -1
            if_retry = False
            test_data = TestDataDFT(mol, name, xc_code=mdft.xc, disp=None)
            mdft.kernel(dm0=test_data.dm1_dft)
        else:
            mdft.max_cycle = args.max_cycle
            if_retry = True
            mdft.kernel()

        for factor in [1.0]:
            if mdft.converged is False and if_retry:
                shift = "dynamic level shift" if unrestricted else "level shift"
                print(f"{method} not converged. Add {shift} with factor {factor}.")
                mdft.level_shift = factor
                if unrestricted:
                    mdft.max_cycle = args.max_cycle * 5
                mdft.kernel()
        if mdft.converged is False:
            if args.require_convergence:
                raise RuntimeError(f"{method} did not converge for {name}")
            print(f"Error: {method} not converged!!! Just use the unconvergence output.")

        dm1_scf = mdft.make_rdm1()
        e_scf = mdft.e_tot
        if post_model_vv10:
            mdft.nlc = "vv10"
            mdft.initialize_grids(mol, dm1_scf)
            enlc = compute_post_scf_vv10(mdft, dm1_scf, unrestricted=unrestricted)
            mdft.nlc = ""
            print(f"Post-SCF VV10 correction for {name}: {enlc:.12g} Ha.")
            e_scf += enlc

    if (
        args.s6 is None
        or args.s8 is None
        or args.s9 is None
        or args.a1 is None
        or args.a2 is None
        or args.alp is None
    ):
        d3 = disp.DFTD3Dispersion(
            mol, xc=test_mode.split("-")[1] if test_mode.endswith("-d3") else "hf",
        )
    else:
        param = {
            "s6": args.s6,
            "s8": args.s8,
            "s9": args.s9,
            "a1": args.a1,
            "a2": args.a2,
            "alp": args.alp,
        }
        d3 = disp.DFTD3Dispersion(mol, param=param)
    d3_energy_force = d3.kernel()

    if args.if_grad and args.max_cycle != -1:
        g = mdft.Gradients()
        g.grid_response = bool(args.grid_response)
        g.xc = mdft.xc
        g.grids = mdft.grids
        if torch.cuda.is_available() and args.device == "cuda" and not args.cpu:
            from cc2cc.utils.modelscf_gpu import get_veff_grad_modified_gpu

            get_veff_grad_modified_gpu(
                g, modeldict, args.max_memory_gpu, unrestricted=unrestricted
            )
        else:
            from cc2cc.utils.modelscf import get_veff_grad_modified

            get_veff_grad_modified(g, modeldict, unrestricted=unrestricted)
        grad_mdft = g.kernel()
        if not unrestricted:
            grad_mdft = np.array(grad_mdft)
        print(f"Net force check: {np.sum(grad_mdft, axis=0)}")
    else:
        grad_mdft = None

    time_ai = timeit.default_timer() - time_ai_start

    # 3.0 Collect data

    if use_gpu:
        dm1_scf = cp.asnumpy(dm1_scf)

    scf_dipole = pyscf.scf.hf.dip_moment(mol=mol, dm=dm1_scf, unit="A.U.")

    dict_ = {
        "name": name,
        "time_ai": time_ai,
        "scf_ene": e_scf,
        "scf_d3bj_ene": e_scf + d3_energy_force[0],
        "scf_dipole_x": scf_dipole[0],
        "scf_dipole_y": scf_dipole[1],
        "scf_dipole_z": scf_dipole[2],
        "converged": None if post_scf else mdft.converged,
        "test_mode": test_mode,
    }

    if post_model_vv10:
        # Otherwise collect_info can add a second VV10 term from the reference density.
        dict_["post_scf_vv10_ene"] = e_scf

    if args.if_grad:
        if grad_mdft is not None:
            dict_.update({"scf_grad": grad_mdft})
            dict_.update({"scf_d3bj_grad": grad_mdft + d3_energy_force[1]})
        else:
            dict_.update({"scf_grad": 0})

    if (DATA_PATH / f"data_{name}.npz").exists():
        data = np.load(DATA_PATH / f"data_{name}.npz", allow_pickle=True)
        if not unrestricted:
            print("\n\n" + "=" * 40)
            print("Molecule from data:")
        print(data["mol"])
        if not unrestricted:
            print("Molecule from PySCF:")
        print(mol.tostring(format="xyz"))
        print(
            f"energy (ai vs dft) {(e_scf - data['e_dft']) * AU2KCALMOL} Kcal/mol"
        )
        print(f"energy (ai vs cc) {(e_scf - data['e_cc']) * AU2KCALMOL} Kcal/mol")

        dm1_dft = data["dm1_dft"]
        dm1_cc = data.get("dm1_cc")
        if (
            dm1_cc is not None
            and dm1_cc.shape == ()
            and dm1_cc.dtype == object
            and dm1_cc.item() is None
        ):
            dm1_cc = None
        dm1_ai = dm1_scf
        print(
            f"electronic density (ai vs dft) {diff_rho(mol, dm1_dft, dm1_ai, mdft.grids)}"
        )
        if dm1_cc is not None:
            print(
                f"electronic density (ai vs cc) {diff_rho(mol, dm1_cc, dm1_ai, mdft.grids)}"
            )
            print(
                f"electronic density (dft vs cc) {diff_rho(mol, dm1_cc, dm1_dft, mdft.grids)}"
            )
        else:
            print(
                "CC reference density unavailable; skipping CC density and dipole comparisons."
            )
        dipole_dft = pyscf.scf.hf.dip_moment(mol=mol, dm=dm1_dft, unit="A.U.")
        print(f"dipole (ai vs dft) {np.linalg.norm(scf_dipole - dipole_dft)}")
        if dm1_cc is not None:
            dipole_cc = pyscf.scf.hf.dip_moment(mol=mol, dm=dm1_cc, unit="A.U.")
            print(f"dipole (ai vs cc) {np.linalg.norm(scf_dipole - dipole_cc)}")
            print(f"dipole (dft vs cc) {np.linalg.norm(dipole_dft - dipole_cc)}")
        if args.if_grad:
            if dm1_cc is None and "grad_dft" not in data and "grad_cc" not in data:
                print(
                    "Reference DFT/CC gradients unavailable; skipping gradient comparisons."
                )
            else:
                grad_dft = data["grad_dft"]
                grad_cc = data["grad_cc"]
                print(f"gradient (ai vs dft) {np.linalg.norm(grad_mdft - grad_dft)}")
                print(f"gradient (ai vs cc) {np.linalg.norm(grad_mdft - grad_cc)}")
                print(f"gradient (dft vs cc) {np.linalg.norm(grad_dft - grad_cc)}")

    data_record.add_data(dict_)
    data_record.save_csv()
