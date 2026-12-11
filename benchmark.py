"""
Benchmark DFT calculations.
Other parameter are from the argparse.
"""

import argparse

import numpy as np
import pyscf.dft
import pyscf.scf.hf

from cc2cc.utils.helper.runtime.computer_info import print_computer_info
from cc2cc.utils.helper.runtime.env_var import DATA_TEST_PATH
from cc2cc.utils.helper.workflow.DataRecord import DataRecord
from cc2cc.utils.mol import gen_mole
from cc2cc.utils.parser import add_args, str2bool
from cc2cc.utils.reference.test_data_dft import TestDataDFT
from cc2cc.utils.helper.workflow.run_helpers import (
    build_record_path,
    load_post_scf_density,
    load_post_scf_vv10,
    release_memory,
    should_skip,
)


def _benchmark_post_vv10(
    mol,
    name: str,
    xc_code: str,
    *,
    grid_level: int,
    use_gpu: bool,
    unrestricted: bool,
) -> dict[str, float]:
    xc = xc_code.lower()
    if xc not in ("b3lyp", "pbe"):
        raise ValueError(f"Unsupported post-vv10 functional: {xc_code}")
    dm1 = load_post_scf_density(
        mol,
        name,
        f"post-{xc}-nl",
        unrestricted=unrestricted,
        grid_level=grid_level,
        use_gpu=use_gpu,
    )
    with np.load(DATA_TEST_PATH / f"{name}_dft.npz", allow_pickle=True) as cached:
        e_dft = float(cached[f"e_dft-{xc}"])

    scf_class = pyscf.dft.UKS if unrestricted else pyscf.dft.RKS
    mf = scf_class(mol)
    if use_gpu:
        import cupy as cp

        mf = mf.to_gpu()
        dm_eval = cp.asarray(dm1)
    else:
        dm_eval = dm1
    mf = mf.density_fit()
    mf.xc = xc
    mf.nlc = "vv10"
    mf.grids.level = grid_level
    mf.verbose = 4
    mf.initialize_grids(mol, dm_eval)
    enlc = load_post_scf_vv10(mf, name, dm_eval, unrestricted=unrestricted)
    dipole = pyscf.scf.hf.dip_moment(mol=mol, dm=dm1, unit="A.U.")
    return {
        f"{xc}_ene": e_dft,
        "post_scf_vv10_correction": enlc,
        f"{xc}-post-vv10_ene": e_dft + enlc,
        "scf_ene": e_dft,
        "post_scf_vv10_ene": e_dft + enlc,
        f"{xc}_dipole_x": float(dipole[0]),
        f"{xc}_dipole_y": float(dipole[1]),
        f"{xc}_dipole_z": float(dipole[2]),
    }


def _benchmark_dft(
    mol,
    name,
    data_record,
    benchmark_method,
    benchmark_disp,
    use_gpu: bool,
    *,
    grid_level: int,
    unrestricted: bool,
) -> None:
    record = {"name": name}
    for xc_code, disp in zip(benchmark_method, benchmark_disp):
        if disp in ("", "None", "none", "null", "Null"):
            disp = None
        if disp is not None and disp.lower() == "post-vv10":
            record.update(
                _benchmark_post_vv10(
                    mol,
                    name,
                    xc_code,
                    grid_level=grid_level,
                    use_gpu=use_gpu,
                    unrestricted=unrestricted,
                )
            )
            continue
        test_data = TestDataDFT(
            mol,
            name,
            xc_code=xc_code,
            disp=disp,
            use_gpu=use_gpu,
        )
        xc_code_disp = xc_code if disp is None else f"{xc_code}-{disp}"
        record.update(
            {
                f"{xc_code_disp}_ene": test_data.e_dft,
                f"{xc_code_disp}_dipole_x": test_data.dft_dipole[0],
                f"{xc_code_disp}_dipole_y": test_data.dft_dipole[1],
                f"{xc_code_disp}_dipole_z": test_data.dft_dipole[2],
            }
        )
    data_record.add_data(record)
    data_record.save_csv()


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark DFT calculations. Other parameters are from the argparse."
    )
    parser.add_argument(
        "--max_cycle",
        type=int,
        default=250,
        help="Maximum number of SCF cycles. Default is 250 and -1 for no iteration.",
    )
    parser.add_argument(
        "--if_grad",
        type=str2bool,
        default=False,
        help="Whether to calculate the force. Default is False.",
    )
    parser.add_argument(
        "--benchmark_method",
        type=str,
        nargs="+",
        default=["b3lyp"],
        help="Benchmark method for DFT calculations. Default is b3lyp.",
    )
    parser.add_argument(
        "--benchmark_disp",
        type=str,
        nargs="+",
        default=None,
        help="Dispersion correction for benchmark DFT calculations. Default is None.",
    )
    parser.add_argument(
        "--conv_tol",
        type=float,
        default=1e-7,
        help="SCF energy convergence tolerance in Hartree. Default is 1e-7.",
    )
    parser.add_argument(
        "--conv_tol_grad",
        type=float,
        default=1e-3,
        help="SCF orbital-gradient convergence tolerance. Default is 1e-3.",
    )
    parser.add_argument(
        "--cpu",
        type=str2bool,
        default=False,
        help="Force the use of CPU even if GPU is available. Default is False.",
    )
    parser.add_argument(
        "--if_rotate",
        type=str2bool,
        default=False,
        help="Whether to use rotation. Default is False.",
    )
    parser.add_argument(
        "--if_rotate_random",
        type=str2bool,
        default=False,
        help="Whether to use random rotation. Default is False.",
    )
    args = add_args(parser)

    print_computer_info(args.device)

    if args.benchmark_disp is None:
        args.benchmark_disp = [None] * len(args.benchmark_method)

    if len(args.benchmark_disp) == 1 and len(args.benchmark_method) > 1:
        args.benchmark_disp = args.benchmark_disp * len(args.benchmark_method)

    if len(args.benchmark_method) != len(args.benchmark_disp):
        raise ValueError(
            "`--benchmark_method` and `--benchmark_disp` must have same length."
        )

    data_record = DataRecord(
        build_record_path(args),
        if_continue=args.if_continue,
    )

    for name_mol in args.name_mol:
        name = f"{name_mol}_{args.basis}"
        mol = None
        try:
            mol = gen_mole(
                name_mol,
                args.basis,
                dataset_name=args.dataset,
                if_rotate=args.if_rotate,
                if_rotate_random=args.if_rotate_random,
            )

            if mol is None:
                print(f"SKIP: {name}")
                continue

            if should_skip(name, data_record, args):
                print(f"SKIP: {name}")
                continue

            print(f"RUN: {name}", flush=True)
            _benchmark_dft(
                mol,
                name,
                data_record,
                args.benchmark_method,
                args.benchmark_disp,
                use_gpu=args.device == "cuda" and not args.cpu,
                grid_level=args.grid_level,
                unrestricted=mol.spin != 0,
            )
        finally:
            del mol
            release_memory(args.device)


if __name__ == "__main__":
    main()
