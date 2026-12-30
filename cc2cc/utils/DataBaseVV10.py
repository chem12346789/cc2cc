"""Load four spatial features and a density-matched VV10 center value."""

from collections import ChainMap

import numpy as np
import torch
from pyscf import gto

from cc2cc.utils.DataBase import DataBase, MAX_GRAD_BATCH_SIZE
from cc2cc.utils.helper.chemistry.vv10_input import load_vv10_input_data
from cc2cc.utils.helper.chemistry.wb97xv_features import normalize_baseline_name
from cc2cc.utils.helper.runtime.env_var import CUBE_MIDDLE, DATA_PATH


class DataBaseVV10(DataBase):
    """Reuse standard targets and batching with a compact VV10 input."""

    def __init__(self, *args, cache_only=False, require_cache=False, **kwargs):
        self.cache_only = cache_only
        self.require_cache = require_cache
        db_args = args[1] if len(args) > 1 else kwargs.get("args")
        if db_args is not None and normalize_baseline_name(
            getattr(db_args, "baseline", "b3lyp")
        ) == "wb97x_v":
            raise ValueError(
                "VV10-input models are unsupported with the wb97x_v baseline "
                "because VV10 is built into wb97x_v."
            )
        super().__init__(*args, **kwargs)

    def _load_data(self, mol_info, name, data):
        if self.if_zmp_ov and not self.if_eval:
            raise ValueError("ZMP OV loss does not support VV10-input models.")
        if self.dtype != torch.float64:
            raise ValueError("VV10-input models require --precision float64.")
        rho_input = self.args.rho_input
        if rho_input == "dft_scf_vv10" or (rho_input == "zmp_vv10" and self.if_eval):
            rho_key = "rho_cube_scf_vv10"
            vv10_key = "exc_scf_vv10_grid"
            dm_key = "dm1_scf_vv10"
            grad_key = "grad2force_scf_vv10"
            weight_key = "grid_weight_response_scf_vv10"
        elif rho_input in ("zmp", "zmp_vv10") and not self.if_eval:
            rho_key = "rho_cube_zmp"
            vv10_key = "exc_post_vv10_grid_zmp"
            dm_key = "dm1_zmp"
            grad_key = "grad2force_zmp"
            weight_key = "grid_weight_response_zmp"
        elif rho_input in ("dft", "dft_d3bj", "dft_d3bj_1", "dft_post_vv10", "zmp"):
            rho_key = "rho_cube_dft"
            vv10_key = "exc_post_vv10_grid"
            dm_key = "dm1_dft"
            grad_key = "grad2force"
            weight_key = "grid_weight_response"
        else:
            raise ValueError(f"No VV10 input mapping for --rho_input {rho_input}.")

        overrides = {}
        mol = None
        dm = None
        unrestricted = None
        force_response = None
        weight_response = None
        if rho_key in data:
            rho = data[rho_key]
        else:
            from pyscf.dft.numint import NumInt
            from cc2cc.utils.reference.reference_b3lyp import get_dft_input

            if dm_key not in data:
                raise ValueError(f"{name}: missing density matrix {dm_key}.")
            mol = self._molecule(mol_info, name, data)
            dm = np.asarray(data[dm_key], dtype=np.float64)
            unrestricted = bool(np.asarray(data["unrestricted"]).item())
            grid = self._rebuild_grid(mol, name, data)
            self.print(f"{name}: reconstructing missing input features.")
            rho = get_dft_input(
                mol, grid, dm, unrestricted=unrestricted, ni=NumInt()
            )["rho_cube_dft"]

        input_level = 5
        features = np.zeros(
            (rho.shape[0], input_level, *rho.shape[2:]), dtype=np.float64
        )
        features[:, :4] = rho[:, :4]
        if input_level == 6 and rho.shape[1] > 5:
            features[:, 5] = rho[:, 5]

        need_force = (
            self.args.if_grad and not self.if_eval and len(rho) < MAX_GRAD_BATCH_SIZE
        )
        need_response = self.if_zmp_response and not self.if_eval
        if not self.if_eval:
            if (
                need_force and rho_input == "dft" and "grad_cc_train" not in data
                and "grad_cc" in data and "grad_dft" in data
            ):
                overrides["grad_cc_train"] = data["grad_cc"] - data["grad_dft"]
            if self.args.if_abs and rho_input != "dft_scf_vv10":
                zmp = rho_input in ("zmp", "zmp_vv10")
                target_key = "tol_delta_zmp_grids" if zmp else "tol_delta_grids"
                baseline_key = "tol_zmp_grids" if zmp else "tol_dft_grids"
                if (
                    target_key not in data and "tol_cc_grids" in data
                    and baseline_key in data
                ):
                    overrides[target_key] = data["tol_cc_grids"] - data[baseline_key]
        response_data = None
        projections = ()
        if need_response:
            response_data = super()._load_zmp_response_data(
                data, name, self.process_input(features)[:, :4]
            )
            nspin = 2 if bool(data["unrestricted"]) else 1
            if response_data["zmp_ov_grid"].chain.shape[3] != nspin:
                raise ValueError(f"{name}: ZMP orbital metadata has inconsistent spin axes.")
            projections = self._projection_densities(response_data)

        if vv10_key not in data or need_force or need_response:
            if dm_key not in data:
                raise ValueError(f"{name}: missing density matrix {dm_key}.")
            if mol is None:
                mol = self._molecule(mol_info, name, data)
                dm = np.asarray(data[dm_key], dtype=np.float64)
                unrestricted = bool(np.asarray(data["unrestricted"]).item())
            owners = None
            if need_force:
                owners, weight_response = self._force_mappings(
                    mol, name, data, dm, unrestricted, grad_key, weight_key,
                    overrides, grad_key in data,
                )
            self.print(f"{name}: loading VV10 input and requested derivatives.")
            vv10, force_response, projected_response = load_vv10_input_data(
                DATA_PATH / "vv10_inputs" / f"data_{name}_{dm_key}.npy",
                mol,
                data["coords"],
                data["weights"],
                dm,
                unrestricted=unrestricted,
                weight_response=weight_response,
                grid_owners=owners,
                projection_dms=projections,
                require_cache=self.require_cache,
            )
            if vv10_key in data:
                cached = np.asarray(data[vv10_key], dtype=np.float64).reshape(-1)
                if cached.shape != vv10.shape or not np.allclose(
                    cached, vv10, rtol=5e-7, atol=1e-10
                ):
                    raise ValueError(
                        f"{name}: {vv10_key} does not match the saved {dm_key} "
                        "and integration grid."
                    )
                vv10 = cached
            if response_data is not None:
                for spin, response in enumerate(projected_response):
                    response_data[f"zmp_response_vv10_features_s{spin}"] = response
        else:
            vv10 = np.asarray(data[vv10_key], dtype=np.float64).reshape(-1)
        if vv10.size != rho.shape[0]:
            raise ValueError(f"{name}: {vv10_key} and {rho_key} have different grid sizes.")

        if self.cache_only:
            return mol_info["natm"], {}

        features[:, 4, CUBE_MIDDLE, CUBE_MIDDLE, CUBE_MIDDLE] = vv10
        overrides[rho_key] = features
        overrides[vv10_key] = vv10
        nlc_energy = np.dot(data["weights"], vv10)
        if rho_input == "dft_scf_vv10" or (
            rho_input == "zmp_vv10" and self.if_eval
        ):
            overrides["e_scf_vv10"] = data["e_scf_vv10"] - nlc_energy
            if self.args.if_abs and not self.if_eval:
                overrides["tol_scf_vv10_grids"] = (
                    data["tol_scf_vv10_grids"] - vv10
                )
            if need_force:
                nlc_gradient = (
                    np.asarray(data["weights"]) @ force_response
                    + vv10 @ weight_response.transpose(2, 0, 1).reshape(len(vv10), -1)
                ).reshape(mol.natm, 3)
                overrides["grad_scf_vv10"] = (
                    data["grad_scf_vv10"] - nlc_gradient
                )
        elif rho_input == "dft_post_vv10":
            overrides["e_post_vv10"] = data["e_dft"]
            if self.args.if_abs and not self.if_eval:
                overrides["exc_post_vv10_grid"] = np.zeros_like(vv10)
            if need_force:
                overrides["grad_post_vv10"] = data["grad_dft"]
        if response_data is not None:
            overrides["_vv10_response_data"] = response_data
        if rho_input == "zmp_vv10" and not self.if_eval:
            overrides["e_post_vv10_zmp"] = data["e_zmp"]
            if self.args.if_abs:
                overrides["exc_post_vv10_grid_zmp"] = np.zeros_like(vv10)

        if need_force:
            if force_response is None or weight_response is None:
                raise RuntimeError(f"{name}: VV10 nuclear response was not produced.")
            if rho_input == "zmp_vv10":
                overrides["grad_post_vv10_zmp"] = data["grad_zmp"]
            mapping = (
                overrides[grad_key] if grad_key in overrides else data[grad_key]
            )
            if mapping.shape[1] < input_level:
                expanded = np.zeros(
                    (mapping.shape[0], input_level, *mapping.shape[2:]),
                    dtype=np.float64,
                )
                expanded[:, :mapping.shape[1]] = mapping
                overrides[grad_key] = expanded

        count, batch = super()._load_data(mol_info, name, ChainMap(overrides, data))
        middle = (
            CUBE_MIDDLE * rho.shape[2] * rho.shape[3]
            + CUBE_MIDDLE * rho.shape[3]
            + CUBE_MIDDLE
        )
        spatial_size = 4 * rho.shape[2] * rho.shape[3] * rho.shape[4]
        batch["input"] = torch.cat(
            (
                batch["input"][:, :4].reshape(len(rho), spatial_size),
                batch["input"][:, 4, middle : middle + 1],
            ),
            dim=1,
        )
        if force_response is not None:
            batch["grad2force"] = torch.cat(
                (
                    batch["grad2force"][:, :4].reshape(
                        len(rho), spatial_size, force_response.shape[1]
                    ),
                    torch.as_tensor(
                        force_response, dtype=torch.float64, device="cpu"
                    ).unsqueeze(1),
                ),
                dim=1,
            )
        return count, batch

    def _load_zmp_response_data(self, data, name, processed_input):
        return data["_vv10_response_data"]

    def _molecule(self, mol_info, name, data):
        if "zmp_constraint_mol" in data:
            mol = gto.Mole().loads(
                str(np.asarray(data["zmp_constraint_mol"]).item())
            )
        else:
            mol = mol_info["mol"]
            xyz = str(np.asarray(data["mol"]).item())
            if mol.tostring(format="xyz") != xyz:
                atoms = [
                    (parts[0], tuple(float(value) for value in parts[1:4]))
                    for parts in (line.split() for line in xyz.splitlines()[2:])
                ]
                mol = mol.set_geom_(atoms, unit="Angstrom", inplace=False)
                mol = self._restore_geometry(mol, name, data)
        if mol.tostring(format="xyz") != str(np.asarray(data["mol"]).item()):
            raise ValueError(f"{name}: saved molecule metadata does not match the archive.")
        return mol

    def _restore_geometry(self, mol, name, data):
        from cc2cc.utils.Grids import Grid

        level = int(data.get("zmp_constraint_grid_level", self.args.grid_level))
        grid = Grid(mol, level, 7)
        if grid.coords is None or grid.atm_idx is None:
            raise ValueError(f"{name}: rebuilt grid has no atom-centered coordinates.")
        coords = np.asarray(data["coords"], dtype=np.float64)
        grid_coords = np.asarray(grid.coords, dtype=np.float64)
        grid_owners = np.asarray(grid.atm_idx)
        owners = np.asarray(data.get("grid_atom_indices", grid_owners))
        if (
            coords.shape != grid_coords.shape
            or owners.shape != grid_owners.shape
            or not np.array_equal(owners, grid_owners)
        ):
            raise ValueError(f"{name}: cannot recover the saved molecular geometry.")
        geometry = mol.atom_coords()
        for atom in range(mol.natm):
            moved = owners == atom
            if not np.any(moved):
                raise ValueError(f"{name}: missing atom-centered grid for atom {atom}.")
            displacement = coords[moved] - grid_coords[moved]
            shift = displacement.mean(axis=0)
            if not np.allclose(displacement, shift, rtol=0, atol=1e-10):
                raise ValueError(f"{name}: cannot recover the saved molecular geometry.")
            geometry[atom] += shift
        return mol.set_geom_(geometry, unit="Bohr", inplace=False)

    def _rebuild_grid(self, mol, name, data):
        from cc2cc.utils.Grids import Grid

        level = int(data.get("zmp_constraint_grid_level", self.args.grid_level))
        grid = Grid(mol, level, 7)
        for key in ("coords", "weights"):
            saved = np.asarray(data[key])
            rebuilt = getattr(grid, key)
            if saved.shape != rebuilt.shape or not np.allclose(
                saved, rebuilt, rtol=0, atol=1e-10
            ):
                raise ValueError(
                    f"{name}: cannot reconstruct missing grid data; "
                    f"the rebuilt grid has different {key}."
                )
        return grid

    def _force_mappings(
        self, mol, name, data, dm, unrestricted, grad_key, weight_key, overrides,
        has_grad_mapping,
    ):
        need_grid = (
            not has_grad_mapping
            or weight_key not in data
            or "grid_atom_indices" not in data
        )
        owners = np.asarray(data["grid_atom_indices"]) if "grid_atom_indices" in data else None
        if need_grid:
            grid = self._rebuild_grid(mol, name, data)
            if owners is not None and (
                grid.atm_idx is None or not np.array_equal(owners, grid.atm_idx)
            ):
                raise ValueError(f"{name}: saved grid atom indices are misaligned.")
            if not has_grad_mapping:
                from cc2cc.utils.reference.reference_b3lyp import get_dft_grad

                self.print(f"{name}: reconstructing missing local force mappings.")
                mappings = get_dft_grad(mol, grid, dm, unrestricted=unrestricted)
                overrides[grad_key] = mappings["grad2force"]
                overrides[weight_key] = mappings["grid_weight_response"]

            if owners is None or (
                weight_key not in data and weight_key not in overrides
            ):
                from pyscf.grad.rks import grids_response_cc

                grid_owners = np.full(len(data["weights"]), -1, dtype=np.int32)
                weight_response = np.zeros(
                    (mol.natm, 3, len(grid_owners)), dtype=np.float64
                )
                offset = 0
                for atom, (coords, weights, response) in enumerate(grids_response_cc(grid)):
                    stop = offset + len(weights)
                    if not (
                        np.allclose(data["coords"][offset:stop], coords, rtol=0, atol=1e-12)
                        and np.allclose(
                            data["weights"][offset:stop], weights, rtol=1e-12, atol=1e-15
                        )
                    ):
                        raise ValueError(f"{name}: reconstructed grid response is misaligned.")
                    grid_owners[offset:stop] = atom
                    weight_response[:, :, offset:stop] = response
                    offset = stop
                if np.any(np.asarray(data["weights"])[offset:] != 0):
                    raise ValueError(f"{name}: nonzero weights follow the atom-centered grid.")
                if owners is None:
                    owners = grid_owners
                if weight_key not in data and weight_key not in overrides:
                    overrides[weight_key] = weight_response
        weight_response = (
            overrides[weight_key] if weight_key in overrides else data[weight_key]
        )
        return owners, np.asarray(weight_response, dtype=np.float64)

    @staticmethod
    def _projection_densities(response_data):
        projected = []
        for spin in range(response_data["zmp_ov_grid"].chain.shape[3]):
            coeff = response_data[f"zmp_ov_mo_coeff_s{spin}"]
            nvir, nocc = response_data[f"zmp_ov_fock_s{spin}"].shape
            co, cv = coeff[:, :nocc], coeff[:, nocc:]
            projection = response_data[f"zmp_response_projection_s{spin}"]
            projection = projection.reshape(len(projection), nvir, nocc)
            dm = np.einsum("pa,kai,qi->kpq", cv, projection, co, optimize=True)
            # Match the orbital-Jacobian normalization of the spatial features.
            projected.append((dm + dm.transpose(0, 2, 1)) * 0.5)
        return projected
