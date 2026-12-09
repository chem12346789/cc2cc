"""
Module for handling molecular data and generating datasets for machine learning tasks, for cube data.
"""

from itertools import product
from collections import ChainMap, Counter
from contextlib import ExitStack
from types import SimpleNamespace
import numpy as np
from pyscf import gto

import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from cc2cc.utils.mol import gen_mole
from cc2cc.utils.helper.runtime.env_var import CUBE_MIDDLE, DATA_PATH, EDGE_SIZE
from cc2cc.utils.helper.runtime.archive import zmp_sidecar_path
from cc2cc.utils.helper.model.data_processing import CUBE_INDEX
from cc2cc.utils.helper.units import AU2KCALMOL
from cc2cc.utils.zmp.zmp_constraints import load_zmp_ov_chain, zmp_cube_layout
from cc2cc.utils.zmp.zmp_ov_training import zmp_ov_cube_offsets

MAX_ERROR_ENERGY = 0.01  # kcal/mol per atom, if the error energy is larger than this value, we set the absolute loss multiplier to 0 to avoid the numerical instability in training.
MAX_GRAD_BATCH_SIZE = 250000  # if the number of gradients is larger than this value, we split the batch into smaller batches to avoid the memory overflow in training.


class BasicDataset(Dataset):
    """
    Documentation for a class.
    """

    def __init__(self, name_list, mol_info_dict, load_data, append_number):
        super().__init__()
        self.data = {}
        self.name_list = []
        total_number_of_atom = 0

        for name in name_list:
            num_data_used, data_dict = load_data(mol_info_dict[name], name)
            total_number_of_atom += num_data_used
            if num_data_used != 0:
                self.data[name] = data_dict
                self.name_list.append(name)

            # Add more copies of the atomic data to balance the dataset.
            # This is useful when we need to have more data for single-atom systems.
            # if num_data_used == 1 and mol_info_dict[name]["charge"] == 0:
            if num_data_used == 1:
                self.name_list.extend([name] * append_number)
                total_number_of_atom += num_data_used * append_number

        print(
            f"Total number of data: {len(self.name_list)}, total number of atoms: {total_number_of_atom}"
        )

    def __len__(self):
        return len(self.name_list)

    def __getitem__(self, idx):
        return self.data[self.name_list[idx]]

    def get_from_name(self, name):
        """
        Get the data from the name.
        """
        if name in self.data:
            return self.data[name]
        else:
            raise KeyError(f"Data for {name} not found.")


class DataBase:
    """Documentation for a class."""

    input_mode = "cube"
    baseline = "b3lyp"

    def __init__(
        self,
        molecule_list,
        args,
        shuffle=True,
        if_eval=False,
        atomic_name_dict=None,
        atomic_energy_dict=None,
        process_input=lambda x: x,
        process_grad2force=lambda x: x,
        verbose=False,
        input_mode="cube",
    ):
        """
        Initialize the DataBase with a list of molecules and arguments.
        Args:
            molecule_list (list): List of molecule names to include in the database.
            args: Arguments containing various settings for the database.
            shuffle (bool): Whether to shuffle the dataset.
        """
        if getattr(args, "zmp_ov_loss", False):
            raise ValueError("--zmp_ov_loss is no longer supported.")
        self.args = args
        self.baseline = getattr(args, "baseline", "b3lyp")
        if self.baseline == "":
            self.baseline = "b3lyp"
        if self.baseline == "pbe":
            raise NotImplementedError(
                "PBE baseline support is unavailable until PBE data generation is complete."
            )
        if self.baseline != "b3lyp":
            raise ValueError(f"Unsupported training baseline: {self.baseline}")
        self.if_zmp_response = getattr(args, "if_zmp_response", False)
        self.if_zmp_ov = getattr(args, "if_zmp_ov", False)
        if (self.if_zmp_response or self.if_zmp_ov) and args.rho_input not in (
            "zmp",
            "zmp_vv10",
        ):
            raise ValueError(
                "ZMP response and OV losses require --rho_input zmp or zmp_vv10."
            )
        self.input_mode = input_mode
        if args.precision == "float64":
            self.dtype = torch.float64
        else:
            self.dtype = torch.float32
        self.if_eval = if_eval
        self.process_input = process_input
        self.process_grad2force = process_grad2force
        self.verbose = verbose
        self.gpu_key = (
            "input",
            "weight",
            "output",
            "energy_target",
            "ae_target",
            "grad2force",
            "grid_weight_response",
            "grad_cc_train",
            "scale_zmp_response",
            "scale_zmp_ov",
        )

        loss_func_dict = {
            "none": lambda x: 1.0,
            "L1Loss": lambda x: np.sum(np.abs(x)),
            "MSELoss": lambda x: np.sum(x**2),
        }
        self.normalise = loss_func_dict[args.normal_type]

        name_list = []
        error_molecule = []
        mol_info_dict = {}
        self.atomic_name_dict = {} if atomic_name_dict is None else atomic_name_dict
        self.atomic_energy_dict = (
            {} if atomic_energy_dict is None else atomic_energy_dict
        )

        training_cycle_list = [""]
        if args.md_number > 0:
            training_cycle_list.extend([f"_{i}" for i in range(1, args.md_number + 1)])

        for (
            name_mol,
            training_cycle_iteration,
        ) in product(
            molecule_list,
            training_cycle_list,
        ):
            name = f"{name_mol}_{args.basis}"

            try:
                mol = gen_mole(
                    name_mol,
                    args.basis,
                    dataset_name=args.dataset,
                    verbose=-1,
                )
                name = f"{name}{training_cycle_iteration}"

                path_name_ = DATA_PATH / f"data_{name}.npz"
                if not (path_name_).exists():
                    self.print(f"No file: {name:>40}")
                    error_molecule.append(name)
                    self.print(f"Error molecule: {error_molecule}")
                    continue
                name_list.append(name)
                if mol.natm == 1 and mol.charge == 0:
                    if atomic_name_dict is None:
                        self.atomic_name_dict[mol.atom_pure_symbol(0)] = name
                        self.print(f"{mol.elements} use {name}")

                mol_info_dict[name] = {
                    "mol": mol,
                    "natm": mol.natm,
                    "elements": mol.elements,
                    "charge": mol.charge,
                    "spin": mol.spin,
                    "nelec": mol.nelectron,
                }

            except ValueError as e:
                self.print(f"Error molecule: {name:>40}, error: {e}")

        # move atomic_name_dict in the head of name_list.
        for iter_atom_name, (atom_key, atom_name) in enumerate(
            self.atomic_name_dict.items()
        ):
            if atom_name in name_list:
                name_list.remove(atom_name)
                name_list.insert(iter_atom_name, atom_name)
            else:
                self.print(
                    f"Warning: atomic {atom_name} as {atom_key} is atom.",
                )
        self.atomic_name_values = set(self.atomic_name_dict.values())
        self.print(name_list)

        self.dataset = BasicDataset(
            name_list, mol_info_dict, self.load_data, self.args.append_mol0
        )
        if not self.dataset:
            raise ValueError("No usable molecules remain after loading the dataset.")
        if args.distributed:
            self.sampler = torch.utils.data.distributed.DistributedSampler(
                self.dataset, shuffle=shuffle
            )
            shuffle = False
        else:
            self.sampler = None
        self.data_gpu = DataLoader(
            self.dataset,
            shuffle=shuffle,
            batch_size=None,
            num_workers=0,
            pin_memory=True,
            sampler=self.sampler,
        )

    def print(self, *args, **kwargs):
        if self.verbose:
            print(*args, **kwargs)

    def __len__(self):
        return len(self.dataset.name_list)

    def process_batch(self, batch, device: str | int = "cuda"):
        """
        Load the batch data to the GPU.
        Note all data is in the list ([data]), so we need to access the first element.
        """
        batch_gpu = {}
        for key, val in batch.items():
            if key in self.gpu_key or (
                key.startswith("zmp_response_") and "_features_s" not in key
            ) or (
                key.startswith(("zmp_ov_fock_s", "zmp_ov_mo_coeff_s"))
            ):
                batch_gpu[key] = val.to(device=device, non_blocking=True)
            else:
                batch_gpu[key] = val
        return batch_gpu

    def load_data(self, mol_info, name):
        """
        Load the data.
        """
        with ExitStack() as stack:
            data = stack.enter_context(
                np.load(DATA_PATH / f"data_{name}.npz", allow_pickle=True)
            )
            addon_path = DATA_PATH / f"data_{name}_addon.npz"
            if addon_path.exists():
                data_addon = stack.enter_context(np.load(addon_path, allow_pickle=True))
                self.print(f"\nLoading data and its addon {name:<40}")
                data = ChainMap(data_addon, data)
            else:
                self.print(f"\nLoading data {name:<40}")
            if (
                not self.if_eval
                and self.args.rho_input in ("zmp", "zmp_vv10")
                and not bool(data.get("zmp_complete", True))
            ):
                self.print(f"Skipping {name}: ZMP data is incomplete (zmp_complete=false).")
                return 0, {}
            return self._load_data(mol_info, name, data)

    def _load_data(self, mol_info, name, data):
        scale = self.args.loss_multiplier
        scale_abs = self.args.loss_multiplier_abs
        scale_grad = self.args.loss_multiplier_grad
        scale_atomic = self.args.loss_multiplier_atomic
        weight_mat = data["weights"]
        if self.args.rho_input == "dft":
            input_mat = data["rho_cube_dft"]
            energy_target = data["e_cc"] - data["e_dft"]
        elif self.args.rho_input in ["dft_d3bj", "dft_d3bj_1"]:
            input_mat = data["rho_cube_dft"]
            energy_target = data["e_cc"] - data[f"e_{self.args.rho_input}"]
        elif self.args.rho_input == "dft_scf_vv10":
            input_mat = data["rho_cube_scf_vv10"]
            energy_target = data["e_cc"] - data["e_scf_vv10"]
        elif self.args.rho_input == "dft_post_vv10":
            input_mat = data["rho_cube_dft"]
            energy_target = data["e_cc"] - data["e_post_vv10"]
        elif self.args.rho_input in ("zmp", "zmp_vv10"):
            if self.if_eval:
                # Evaluation has no ZMP density; VV10 uses SCF-VV10 instead.
                if self.args.rho_input == "zmp_vv10":
                    input_mat = data["rho_cube_scf_vv10"]
                    energy_target = data["e_cc"] - data["e_scf_vv10"]
                else:
                    input_mat = data["rho_cube_dft"]
                    energy_target = data["e_cc"] - data["e_dft"]
            else:
                input_mat = data["rho_cube_zmp"]
                if self.args.rho_input == "zmp_vv10":
                    energy_target = data["e_cc"] - data["e_post_vv10_zmp"]
                else:
                    energy_target = data["e_cc"] - data["e_zmp"]
        else:
            raise ValueError(f"No input_mat in data: {self.args.rho_input}")

        data_dict = {
            "input": self.process_input(input_mat),
            "weight": weight_mat.reshape((-1, 1)),
        }
        print(np.std(data_dict["input"]))

        del input_mat, weight_mat

        if self.if_zmp_response and not self.if_eval:
            data_dict.update(
                self._load_zmp_response_data(data, name, data_dict["input"])
            )
        if self.if_zmp_ov and not self.if_eval:
            data_dict.update(self._load_zmp_ov_data(data, name, data_dict["input"]))

        if self.if_eval:
            data_dict["output"] = 0
            data_dict["grad2force"] = 0
            data_dict["grid_weight_response"] = 0
            data_dict["grad_cc_train"] = 0
        else:
            data_dict["output"] = 0
            if self.args.if_abs:
                if self.args.output_target == "tol_delta_grids":
                    if self.args.rho_input in ("dft", "dft_d3bj", "dft_d3bj_1"):
                        output_mat = data["tol_delta_grids"]
                    elif self.args.rho_input == "dft_scf_vv10":
                        output_mat = (
                            data["tol_cc_grids"] - data["tol_scf_vv10_grids"]
                        )
                    elif self.args.rho_input == "dft_post_vv10":
                        output_mat = (
                            data["tol_delta_grids"] - data["exc_post_vv10_grid"]
                        )
                    elif self.args.rho_input in ("zmp", "zmp_vv10"):
                        output_mat = data["tol_delta_zmp_grids"]
                        if self.args.rho_input == "zmp_vv10":
                            output_mat = (
                                output_mat - data["exc_post_vv10_grid_zmp"]
                            )
                    else:
                        raise ValueError(
                            f"No output_mat in data: {self.args.rho_input}"
                        )
                else:
                    raise ValueError(f"No output_target: {self.args.output_target}")
                data_dict["output"] = output_mat.reshape((-1, 1))
                del output_mat

                if self.args.if_relative_weight_abs:
                    scale_abs /= (
                        self.normalise(data_dict["output"] * data_dict["weight"])
                        + self.args.relative_weight_epsilon
                    )
                error_energy = AU2KCALMOL * abs(
                    energy_target - np.sum(data_dict["output"] * data_dict["weight"])
                )
                if error_energy > MAX_ERROR_ENERGY * mol_info["natm"]:
                    self.print(
                        f"Warning: Large error energy {error_energy:>9.6f} kcal/mol "
                        f"for {name:>40} set to 0 in absolute loss calculation.",
                    )
                    scale_abs = 0

            if self.args.if_grad and len(data_dict["input"]) < MAX_GRAD_BATCH_SIZE:
                if self.args.rho_input == "dft":
                    grad2force = data["grad2force"]
                    grad_cc_train = data["grad_cc_train"]
                elif self.args.rho_input in ["dft_d3bj", "dft_d3bj_1"]:
                    grad2force = data["grad2force"]
                    grad_cc_train = (
                        data["grad_cc"] - data[f"grad_{self.args.rho_input}"]
                    )
                elif self.args.rho_input == "dft_scf_vv10":
                    grad2force = data["grad2force_scf_vv10"]
                    grad_cc_train = data["grad_cc"] - data["grad_scf_vv10"]
                elif self.args.rho_input == "dft_post_vv10":
                    grad2force = data["grad2force"]
                    grad_cc_train = data["grad_cc"] - data["grad_post_vv10"]
                elif self.args.rho_input in ("zmp", "zmp_vv10"):
                    grad2force = data["grad2force_zmp"]
                    if self.args.rho_input == "zmp_vv10":
                        grad_cc_train = (
                            data["grad_cc"] - data["grad_post_vv10_zmp"]
                        )
                    else:
                        grad_cc_train = data["grad_cc"] - data["grad_zmp"]
                else:
                    raise ValueError(f"No grad in data: {self.args.rho_input}")
                data_dict["grad2force"] = self.process_grad2force(grad2force)
                if self.args.rho_input in ("zmp", "zmp_vv10"):
                    response_key = "grid_weight_response_zmp"
                elif self.args.rho_input == "dft_scf_vv10":
                    response_key = "grid_weight_response_scf_vv10"
                else:
                    response_key = "grid_weight_response"
                if response_key not in data:
                    raise ValueError(
                        f"{name}: missing {response_key}; regenerate force mappings."
                    )
                data_dict["grid_weight_response"] = data[response_key].reshape(
                    -1, len(data["weights"])
                ).T
                data_dict["grad_cc_train"] = grad_cc_train.reshape(-1)
                if mol_info["natm"] > 1 and self.args.if_relative_weight_grad:
                    scale_grad /= (
                        self.normalise(grad_cc_train)
                        + self.args.relative_weight_epsilon
                    )
            else:
                data_dict["grad2force"] = 0
                data_dict["grid_weight_response"] = 0
                data_dict["grad_cc_train"] = 0

        element_counts = Counter(mol_info["elements"])
        atomic_systems = list(element_counts.keys())
        atomic_stoichiometry = list(element_counts.values())
        num_data_used = mol_info["natm"]
        if num_data_used == 1:
            data_weight = self.args.mol0_weighting
        else:
            data_weight = num_data_used
        self.print(f"data_weight: {data_weight:>6.3f}")

        ae_target = 0.0
        if self.args.if_atomic:
            if name in self.atomic_name_values:
                assert mol_info["natm"] == 1
                atom_name = mol_info["elements"][0]
                self.atomic_energy_dict[atom_name] = energy_target
            else:
                ae_target += energy_target
                for i_system in range(len(atomic_systems)):
                    system_atom = atomic_systems[i_system]
                    if system_atom in self.atomic_energy_dict:
                        ae_target -= (
                            atomic_stoichiometry[i_system]
                            * self.atomic_energy_dict[system_atom]
                        )
                    else:
                        self.print(
                            f"Warning: {system_atom} not found in atomic_name_dict, "
                            "skipping atomic energy calculation."
                        )
                        break

        data_dict["energy_target"] = energy_target
        data_dict["ae_target"] = ae_target
        data_dict["name"] = name
        data_dict["atomic_systems"] = atomic_systems
        data_dict["atomic_stoichiometry"] = atomic_stoichiometry
        data_dict["data_weight"] = data_weight

        if self.args.if_relative_weight:
            scale /= self.normalise(energy_target) + self.args.relative_weight_epsilon
        if self.args.if_atomic and self.args.if_relative_weight_atomic:
            scale_atomic /= (
                self.normalise(ae_target) + self.args.relative_weight_epsilon
            )
        if abs(ae_target) < 1e-10:
            self.print(
                f"Warning: ae_target is too small {ae_target:>6.3f} for {name:>40}, set to 0.0 to turn it off in the atomic loss calculation."
            )
            scale_atomic = 0

        data_dict["scale"] = data_weight * scale
        data_dict["scale_abs"] = data_weight * scale_abs
        if self.args.if_relative_weight_grad:
            data_dict["scale_grad"] = scale_grad
        else:
            data_dict["scale_grad"] = data_weight * scale_grad
        data_dict["scale_atomic"] = data_weight * scale_atomic
        if self.if_zmp_response and not self.if_eval:
            data_dict["scale_zmp_response"] = (
                data_weight * getattr(self.args, "loss_multiplier_zmp_response", 1.0)
            )
        if self.if_zmp_ov and not self.if_eval:
            data_dict["scale_zmp_ov"] = (
                data_weight * getattr(self.args, "loss_multiplier_zmp_ov", 1.0)
            )

        self.print(
            f"Adjusted scale: {scale:>6.3f}, grad {scale_grad:>6.3f}, atomic {scale_atomic:>6.3f}, abs {scale_abs:>6.3f}",
        )

        for key, value in data_dict.items():
            if key in self.gpu_key or (
                key.startswith("zmp_response_") and "_features_s" not in key
            ) or (
                key.startswith(("zmp_ov_fock_s", "zmp_ov_mo_coeff_s"))
            ):
                if isinstance(value, np.ndarray):
                    self.print(f"key: {key}, shape: {value.shape}")
                dtype = (
                    torch.float64
                    if key.startswith(("zmp_response_", "zmp_ov_"))
                    or key == "scale_zmp_ov"
                    else self.dtype
                )
                data_dict[key] = torch.as_tensor(value, dtype=dtype, device="cpu")

        return num_data_used, data_dict

    def _load_zmp_ov_data(self, data, name, processed_input):
        if "zmp_constraint_mo_occ" not in data:
            raise ValueError(f"{name}: missing ZMP orbital occupation metadata.")
        if "zmp_constraint_baseline_vv10" not in data:
            raise ValueError(f"{name}: missing ZMP baseline metadata.")
        baseline_vv10 = bool(np.asarray(data["zmp_constraint_baseline_vv10"]).item())
        if baseline_vv10 != (self.args.rho_input == "zmp_vv10"):
            raise ValueError(f"{name}: ZMP OV baseline does not match rho_input.")

        occupations = np.asarray(data["zmp_constraint_mo_occ"])
        if occupations.ndim != 2 or len(occupations) not in (1, 2):
            raise ValueError(f"{name}: invalid ZMP occupation shape {occupations.shape}.")
        chain = load_zmp_ov_chain(DATA_PATH / f"data_{name}.npz", data)
        cube_type, cube_size = zmp_cube_layout(data)
        samples = self._zmp_cube_samples(cube_size, processed_input)
        offsets = zmp_ov_cube_offsets(cube_type)[samples]
        expected_samples = processed_input.shape[2] if processed_input.ndim == 3 else 1
        if (
            chain.shape[0] != processed_input.shape[0]
            or chain.shape[1] < processed_input.shape[1]
            or len(offsets) != expected_samples
        ):
            raise ValueError(f"{name}: compact ZMP OV sidecar does not match model inputs.")
        mol = gto.Mole().loads(str(data["zmp_constraint_mol"]))
        if "zmp_constraint_mo_coeff" not in data:
            raise ValueError(f"{name}: missing ZMP orbital coefficient metadata.")
        coeff = np.asarray(data["zmp_constraint_mo_coeff"], dtype=np.float64)
        if coeff.shape != (len(occupations), mol.nao, occupations.shape[1]):
            raise ValueError(f"{name}: invalid ZMP orbital coefficient shape {coeff.shape}.")
        result = {
            "zmp_ov_grid": SimpleNamespace(
                mol=mol, coords=data["zmp_constraint_coords"], samples=samples,
                offsets=offsets, chain=chain,
            )
        }
        for spin, occ in enumerate(occupations):
            occupation = 2 if len(occupations) == 1 else 1
            if not np.all((occ == 0) | (occ == occupation)):
                raise ValueError(f"{name}: ZMP OV requires integer occupations.")
            fock_key = f"zmp_fock_ov_s{spin}"
            if fock_key not in data:
                raise ValueError(f"{name}: missing ZMP OV data {fock_key}.")
            fock = np.asarray(data[fock_key], dtype=np.float64)
            nocc = np.count_nonzero(occ)
            if fock.shape != (len(occ) - nocc, nocc):
                raise ValueError(f"{name}: ZMP OV orbital dimensions do not match.")
            result[f"zmp_ov_fock_s{spin}"] = fock
            result[f"zmp_ov_mo_coeff_s{spin}"] = coeff[spin][:, np.argsort(occ == 0, kind="stable")]
        return result

    def _load_zmp_response_data(self, data, name, processed_input):
        required = (
            "zmp_observable_reference",
            "zmp_observable_target",
            "zmp_constraint_mo_coeff",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(
                f"{name}: missing ZMP response data {missing}; regenerate with "
                "--zmp_observable_response true."
            )
        if self.args.rho_input == "zmp_vv10" and (
            "zmp_constraint_baseline_vv10" not in data
            or not bool(np.asarray(data["zmp_constraint_baseline_vv10"]).item())
        ):
            raise ValueError(
                f"{name}: VV10-aware ZMP response data is missing; regenerate with "
                "--zmp_response_vv10 true."
            )

        response_data = {
            "zmp_response_reference": np.asarray(
                data["zmp_observable_reference"], dtype=np.float64
            ),
            "zmp_response_target": np.asarray(
                data["zmp_observable_target"], dtype=np.float64
            ),
        }
        nspin = len(data["zmp_constraint_mo_coeff"])
        for spin in range(nspin):
            file_key = f"zmp_potential_feature_file_s{spin}"
            response_key = f"zmp_observable_response_s{spin}"
            baseline_key = f"zmp_baseline_potential_coeff_s{spin}"
            missing = [
                key for key in (file_key, response_key, baseline_key) if key not in data
            ]
            if missing:
                raise ValueError(
                    f"{name}: missing ZMP response data {missing}; regenerate with "
                    "--zmp_observable_response true."
                )

            feature_path = zmp_sidecar_path(DATA_PATH, data[file_key])
            if not feature_path.is_file():
                raise FileNotFoundError(
                    f"{name}: missing ZMP response sidecar {feature_path}."
                )
            features = np.load(feature_path, mmap_mode="c")
            response_data[f"zmp_response_features_s{spin}"] = (
                self._process_zmp_response_features(features, processed_input)
            )
            response_data[f"zmp_response_matrix_s{spin}"] = np.asarray(
                data[response_key], dtype=np.float64
            )
            response_data[f"zmp_response_baseline_s{spin}"] = np.asarray(
                data[baseline_key], dtype=np.float64
            )
        return response_data

    def _zmp_cube_samples(self, cube_size, processed_input):
        if processed_input.ndim == 2:
            if cube_size == EDGE_SIZE**3:
                center = CUBE_MIDDLE * (EDGE_SIZE**2 + EDGE_SIZE + 1)
                return slice(center, center + 1)
            if cube_size != 1:
                raise ValueError("ZMP sidecar does not match center-only model inputs.")
        if self.input_mode in CUBE_INDEX and cube_size == EDGE_SIZE**3:
            indices = CUBE_INDEX[self.input_mode]
            return np.ravel_multi_index(
                (indices[:, 0], indices[:, 1], indices[:, 2]), (EDGE_SIZE,) * 3
            )
        return slice(None)

    def _process_zmp_response_features(self, features, processed_input):
        if features.ndim != 4:
            raise ValueError(
                "ZMP response feature sidecars must have axes "
                "(center, feature, cube_sample, observable)."
            )
        samples = self._zmp_cube_samples(features.shape[2], processed_input)
        features = features[:, : processed_input.shape[1], samples, :]
        if features.shape[:3] != (
            processed_input.shape[0],
            processed_input.shape[1],
            processed_input.shape[2] if processed_input.ndim == 3 else 1,
        ):
            raise ValueError(
                f"ZMP response sidecar shape {features.shape[:3]} does not match "
                f"model input shape {processed_input.shape}."
            )
        return features
