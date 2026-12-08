""" """

import argparse
import copy

import numpy as np

import pyscf
import pyscf.md

from cc2cc.utils.Grids import Grid
from cc2cc.utils.helper.runtime.computer_info import print_computer_info
from cc2cc.utils.helper.runtime.archive import (
    update_npz_fields_atomic,
    validate_cached_reference,
)
from cc2cc.utils.helper.runtime.env_var import DATA_PATH
from cc2cc.utils.mol import gen_mole
from cc2cc.utils.parser import (
    add_args,
    config_list,
    gen_name_args,
    process_config,
    str2bool,
)
from cc2cc.utils.helper.chemistry.rotate import rotate
from cc2cc.utils.helper.chemistry.tensor_helper import set_einsum_device
from cc2cc.utils.helper.units import AU2KCALMOL
from cc2cc.utils.reference.reference_vv10 import get_scf_vv10_data
from cc2cc.utils.reference.reference_zmp import backfill_zmp_constraints
from cc2cc.generate_cc_data import cc
from cc2cc.generate_pbe_data import generate_pbe_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate the inversed potential and energy."
    )
    parser.add_argument(
        "--gen_config",
        type=str,
        default="gen_test.json",
        help="Path to JSON file defining train/eval splits.",
    )
    parser.add_argument(
        "--baseline",
        choices=("b3lyp", "pbe"),
        default="b3lyp",
        help="PBE writes a separate supplement using an existing CC/ZMP archive.",
    )
    parser.add_argument(
        "--if_eval",
        type=str2bool,
        default=False,
        help="Whether to use the evaluation mode in generating the data. Default is False.",
    )
    parser.add_argument(
        "--mp_number",
        type=int,
        default=0,
        help="Number of the current training cycle. Default is 0.",
    )
    parser.add_argument(
        "--mp_total",
        type=int,
        default=3,
        help="Total number of training cycles. Default is 3.",
    )
    parser.add_argument(
        "--check_convergence",
        type=str2bool,
        default=True,
        help="Whether to check the convergence of the wave function. Default is True.",
    )
    parser.add_argument(
        "--check_post_vv10_gradient",
        type=str2bool,
        default=False,
        help="Check fixed-density and relaxed VV10 gradients for cached training data.",
    )
    parser.add_argument(
        "--zmp_feature_ov",
        type=str2bool,
        default=True,
        help="Stream feature/occupied-virtual rotation Jacobians to float64 sidecars.",
    )
    parser.add_argument(
        "--zmp_observable_response",
        type=str2bool,
        default=True,
        help="Generate compact dipole, second-moment and atom-projection response data.",
    )
    parser.add_argument(
        "--zmp_response_vv10",
        type=str2bool,
        default=False,
        help="Include the post-DFT VV10 potential in the ZMP response baseline.",
    )
    parser.add_argument(
        "--zmp_constraint_metadata",
        type=str2bool,
        default=False,
        help="Generate fixed-reference orbital metadata without other ZMP constraints.",
    )
    parser.add_argument(
        "--zmp_response_block_size",
        type=int,
        default=32,
        help="Number of grid centers per ZMP constraint generation block.",
    )
    parser.add_argument(
        "--zmp_response_gap_floor",
        type=float,
        default=1e-3,
        help="Positive response denominator floor in Hartree; nonpositive gaps are errors.",
    )
    args = add_args(parser)
    if args.baseline == "pbe" and args.zmp_response_vv10:
        parser.error("--baseline pbe does not support --zmp_response_vv10.")

    print_computer_info(args.device)
    set_einsum_device(args.device)
    print(f"parallel_einsum device: {args.device}", flush=True)

    gen_config = process_config(args.gen_config)
    train_str_list = config_list(gen_config, "train")
    eval_str_list = config_list(gen_config, "eval")
    train_str_list = gen_name_args(train_str_list, args.dataset, args.name_mol_reverse)
    eval_str_list = gen_name_args(eval_str_list, args.dataset, args.name_mol_reverse)

    if args.if_eval:
        if args.mp_total != 0:
            name_mol_list = eval_str_list[args.mp_number :: args.mp_total]
        else:
            name_mol_list = eval_str_list
        evaluate = True
    else:
        train_exclude = set(gen_name_args(
            config_list(gen_config, "train_exclude"), args.dataset,
            args.name_mol_reverse, if_exclude=True,
        ))
        train_str_list = [name for name in train_str_list if name not in train_exclude]
        if args.mp_total != 0:
            name_mol_list = train_str_list[args.mp_number :: args.mp_total]
        else:
            name_mol_list = train_str_list
        evaluate = False

    error_molecule = []
    print(f"Name Molecule List: {name_mol_list}")

    for name_mol in name_mol_list:
        name = f"{name_mol}_{args.basis}"

        try:
            mol = gen_mole(
                name_mol,
                args.basis,
                dataset_name=args.dataset,
            )

            if mol is None:
                print(f"SKIP: {name_mol} due to missing molecule file.")
                continue

            if args.md_number != 0 and mol.natm != 1:
                if not (DATA_PATH / f"{name}.traj.npz").exists():
                    # sample the molecular CONFORMATIONS through MD
                    mol_md = mol.copy()
                    mol_md.basis = "def2-svp"
                    if mol_md.spin != 0:
                        myks = mol_md.UKS()
                        myks.xc = "b3lyp"
                    else:
                        myks = mol_md.RKS()
                        myks.xc = "b3lyp"

                    # initial velocities from a Maxwell-Boltzmann distribution [T in K and velocities are returned in (Bohr/ time a.u.)]
                    init_veloc = pyscf.md.distributions.MaxwellBoltzmannVelocity(
                        mol_md, T=2500
                    )

                    # We set the initial velocity by passing to "veloc",
                    # T is the ensemble temperature in K and taut is the Berendsen Thermostat time constant given in time a.u.
                    myintegrator = pyscf.md.integrators.NVTBerendson(
                        myks,
                        T=2500,
                        taut=50,
                        dt=0.5 / 0.024188843265857,
                        steps=1000,
                        veloc=init_veloc,
                        incore_anyway=True,
                        frames=[],
                    ).run()
                    save_frames_list = myintegrator.frames[::20]
                    save_coords = np.array([frame.coord for frame in save_frames_list])
                    np.savez(DATA_PATH / f"{name}.traj", coords=save_coords)

                load_coords = np.load(DATA_PATH / f"{name}.traj.npz")["coords"]
                traj_mole_pool = []
                for frame_coords in load_coords:
                    molecule = np.array(copy.deepcopy(mol.atom), dtype=object)
                    for i, pos in enumerate(frame_coords):
                        molecule[i][1:] = pos.tolist()
                    molecule, _ = rotate(molecule, solve_symmetry=True, verbose=0)
                    traj_mole_pool.append(molecule.copy())
                    if len(traj_mole_pool) > args.md_number:
                        print(molecule)
                        break

                mol = pyscf.M(
                    atom=traj_mole_pool[args.md_number],
                    basis=mol.basis,
                    ecp=mol.ecp,
                    spin=mol.spin,
                    charge=mol.charge,
                    unit="B",
                )
                print(f"MD frame number: {args.md_number}", flush=True)
                print(f"Molecule atoms:\n{mol.atom}", flush=True)

            if args.md_number != 0:
                if mol.natm != 1:
                    name = f"{name}_{args.md_number}"
                else:
                    continue  # for single atom, no need to do md
            print(f"Processing: {name}", flush=True)

            grids = Grid(mol, args.grid_level, 7)
            unrestricted = mol.spin != 0
            data_path = DATA_PATH / f"data_{name}.npz"

            if args.baseline == "pbe":
                generate_pbe_data(
                    mol,
                    grids,
                    name,
                    args,
                    evaluate=evaluate,
                    unrestricted=unrestricted,
                )
            elif args.if_continue:
                if evaluate:
                    if not data_path.is_file():
                        raise ValueError(f"{name}: no evaluation archive to continue.")
                    source_stat = data_path.stat()
                    with np.load(data_path, allow_pickle=False) as archive:
                        # Legacy evaluation archives may contain pickled CC placeholders.
                        keys = (
                            "mol", "charge", "spin", "coords", "weights",
                            "dm1_dft", "e_dft",
                        )
                        data = {key: archive[key] for key in keys}
                        if "unrestricted" in archive.files:
                            data["unrestricted"] = archive["unrestricted"]
                    nao = mol.nao_nr()
                    density_shape = (2, nao, nao) if unrestricted else (nao, nao)
                    if data["dm1_dft"].shape != density_shape:
                        raise ValueError(
                            f"{name}: cached DFT density has different spin treatment."
                        )
                    data.setdefault("unrestricted", unrestricted)
                    validate_cached_reference(
                        mol, grids, name, data, unrestricted=unrestricted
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
                    scf_vv10_data["unrestricted"] = unrestricted
                    update_npz_fields_atomic(
                        data_path, scf_vv10_data, expected_stat=source_stat
                    )
                    print(f"UPDATED: {name} SCF-VV10 evaluation data.", flush=True)
                else:
                    backfill_zmp_constraints(
                        mol, grids, name, args, unrestricted=unrestricted
                    )
            else:
                cached_data = None
                if not evaluate and data_path.is_file():
                    with np.load(data_path, allow_pickle=False) as archive:
                        cached_data = dict(archive)
                cc(
                    mol,
                    grids,
                    name,
                    args,
                    evaluate=evaluate,
                    unrestricted=unrestricted,
                    cached_data=cached_data,
                )

        except (KeyError, ValueError, RuntimeError) as e:
            print(f"ERROR: {name_mol} {args.md_number}")
            print(e)
            error_molecule.append(name)
            print(f"Error molecule: {error_molecule}")
        finally:
            print(f"Processed: {name_mol} {args.md_number}")
            print("========================================\n\n")
        print()

    print(f"Error molecule: {error_molecule}")
