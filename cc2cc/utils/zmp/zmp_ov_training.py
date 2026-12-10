"""Factorized occupied-virtual contractions and fixed-reference grid caches."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from pyscf.dft import numint

from cc2cc.utils.helper.model.data_processing import CUBE_INDEX
from cc2cc.utils.helper.runtime.env_var import CUBE_MIDDLE, EDGE_LEN, EDGE_SIZE


def zmp_ov_cube_offsets(cube_type):
    if cube_type == "center":
        return np.zeros((1, 3), dtype=np.float64)
    indices = (
        CUBE_INDEX["cube5"] if cube_type == "cube5"
        else np.indices((EDGE_SIZE,) * 3).reshape(3, -1).T
    )
    return (indices - CUBE_MIDDLE) * EDGE_LEN


class _Gpu4PySCFAOEvaluator:
    def __init__(self, grid, device, mo_coefficients, tile_size):
        import ctypes

        import cupy as cp
        from gpu4pyscf.dft import numint as gpu_numint

        from cc2cc.utils.GridsGPU import get_cached_gdftopt

        self.device_index = (
            torch.cuda.current_device() if device.index is None else device.index
        )
        self.cp = cp
        stream = torch.cuda.current_stream(device)
        with cp.cuda.Device(self.device_index), cp.cuda.ExternalStream(
            stream.cuda_stream
        ):
            self.gdftopt = get_cached_gdftopt(grid, grid.mol)
            self.sorted_mol = self.gdftopt._sorted_mol
            self.centers = cp.asarray(grid.coords, dtype=cp.float64)
            self.offsets = cp.asarray(grid.offsets, dtype=cp.float64)
            self.shls_idx = cp.arange(self.sorted_mol.nbas, dtype=cp.int32)
            self.ao_loc = cp.asarray(
                self.sorted_mol.ao_loc_nr(), dtype=cp.int32
            )
            self.ctr_offsets = self.gdftopt.l_ctr_offsets
            self.nctr = self.ctr_offsets.size - 1
            self.kernel = gpu_numint.libgdft.GDFTeval_gto
            self.basis_transform = cp.asarray(self.gdftopt.coeff)
            self.mo_coefficients = tuple(
                torch.from_dlpack(
                    self.basis_transform
                    @ cp.from_dlpack(torch.utils.dlpack.to_dlpack(coeff))
                )
                for coeff in mo_coefficients
            )

            self.ncenters_per_tile = min(tile_size, len(grid.coords))
            self.ncube = len(grid.offsets)
            self.ngrids = self.ncenters_per_tile * self.ncube
            self.coords = cp.empty(3 * self.ngrids, dtype=cp.float64)
            self.ao = cp.empty(
                (4, self.sorted_mol.nao, self.ngrids), dtype=cp.float64
            )

        self._ctypes = ctypes
        self._deriv = ctypes.c_int(1)
        self._cart = ctypes.c_int(self.sorted_mol.cart)
        self._ngrid_arg = ctypes.c_int(self.ngrids)
        self._nao_arg = ctypes.c_int(self.sorted_mol.nao)
        self._nctr_arg = ctypes.c_int(self.nctr)
        self._output_ptr = ctypes.cast(self.ao.data.ptr, ctypes.c_void_p)
        self._coords_ptr = ctypes.cast(self.coords.data.ptr, ctypes.c_void_p)
        self._shls_ptr = ctypes.cast(self.shls_idx.data.ptr, ctypes.c_void_p)
        self._ao_loc_ptr = ctypes.cast(self.ao_loc.data.ptr, ctypes.c_void_p)
        self._ctr_offsets_ptr = self.ctr_offsets.ctypes.data_as(
            ctypes.c_void_p
        )
        self._bas_ptr = self.sorted_mol._bas.ctypes.data_as(ctypes.c_void_p)
        self._envs_cache = self.gdftopt.envs_cache
        self._envs_ptr = ctypes.byref(self._envs_cache)

    def evaluate(self, co, start, stop):
        cp = self.cp
        ctypes = self._ctypes
        ncenters = stop - start
        npoints = ncenters * self.ncube
        stream = torch.cuda.current_stream(co.device)
        with cp.cuda.Device(self.device_index), cp.cuda.ExternalStream(
            stream.cuda_stream
        ):
            for axis in range(3):
                plane = self.coords[
                    axis * self.ngrids : (axis + 1) * self.ngrids
                ]
                active = plane[:npoints].reshape(ncenters, self.ncube)
                cp.add(
                    self.centers[start:stop, axis, None],
                    self.offsets[None, :, axis],
                    out=active,
                )
                if ncenters < self.ncenters_per_tile:
                    cp.copyto(plane[npoints:], active[-1, -1])

            err = self.kernel(
                ctypes.cast(cp.cuda.get_current_stream().ptr, ctypes.c_void_p),
                self._output_ptr,
                self._deriv,
                self._cart,
                self._coords_ptr,
                self._ngrid_arg,
                self._shls_ptr,
                self._ao_loc_ptr,
                self._nao_arg,
                self._ctr_offsets_ptr,
                self._nctr_arg,
                self._ctr_offsets_ptr,
                self._bas_ptr,
                self._envs_ptr,
            )
            if err != 0:
                raise RuntimeError(f"CUDA error evaluating AO values (code {err}).")

            ao = torch.from_dlpack(self.ao.transpose(0, 2, 1))
            ao = ao[:, :npoints]
        return ao, ao @ co


def zmp_ov_gpu_grid(
    grid: SimpleNamespace,
    device: torch.device,
    mo_coefficients,
    tile_size: int,
) -> _Gpu4PySCFAOEvaluator:
    if device.type != "cuda":
        raise ValueError("The GPU4PySCF ZMP AO backend requires a CUDA training device.")
    return _Gpu4PySCFAOEvaluator(grid, device, mo_coefficients, tile_size)


def _ao_values(grid, co, start, stop):
    if isinstance(grid, _Gpu4PySCFAOEvaluator):
        return grid.evaluate(co, start, stop)
    coords = (
        grid.coords[start:stop, None, :] + grid.offsets
    ).reshape(-1, 3)
    ao = torch.as_tensor(
        numint.eval_ao(grid.mol, coords, deriv=1),
        dtype=torch.float64,
        device=co.device,
    )
    return ao, ao @ co


class ZmpOvCorrection(torch.autograd.Function):
    """Apply the OV map and its adjoint without retaining AO tiles or Jacobians."""

    @staticmethod
    def forward(ctx, density_gradient, coeff, nocc, grid, tile_size):
        co, cv = coeff[:, :nocc], coeff[:, nocc:]
        ctx.save_for_backward(co, cv)
        ctx.gradient_shape = density_gradient.shape
        ctx.grid = grid
        ctx.tile_size = tile_size
        # Project to the virtual orbitals after integration, not at every sample.
        correction = torch.zeros_like(co, dtype=torch.float64, device=co.device)
        for start in range(0, len(density_gradient), tile_size):
            stop = min(start + tile_size, len(density_gradient))
            ao, occ = _ao_values(grid, co, start, stop)
            weight = density_gradient[start:stop].reshape(-1, 4)
            correction.addmm_(torch.einsum("gd,dgp->gp", weight, ao).T, occ[0])
            correction.addmm_(
                ao[0].T, torch.einsum("gd,dgi->gi", weight[:, 1:], occ[1:])
            )
        return cv.T @ correction

    @staticmethod
    def backward(ctx, grad_correction):
        co, cv = ctx.saved_tensors
        grad_ao = cv @ grad_correction
        gradient = torch.empty(
            ctx.gradient_shape, dtype=torch.float64, device=co.device
        )
        for start in range(0, len(gradient), ctx.tile_size):
            stop = min(start + ctx.tile_size, len(gradient))
            ao, occ = _ao_values(ctx.grid, co, start, stop)
            direct = torch.einsum("dgp,gp->gd", ao, occ[0] @ grad_ao.T)
            direct[:, 1:] += torch.einsum("dgi,gi->gd", occ[1:], ao[0] @ grad_ao)
            gradient[start:stop] = direct.reshape_as(gradient[start:stop])
        return gradient, None, None, None, None


class GaussianOrbitalCache:
    """Keep the complete fixed-reference grid factors resident on one device."""

    def __init__(
        self,
        name,
        input_cpu,
        weight_cpu,
        data,
        device,
        block_size,
        input_tolerance=5e-8,
    ):
        self.name = name
        self.device = torch.device(device)
        self.dtype = torch.float64
        self.block_size = block_size

        required = (
            "zmp_constraint_mol",
            "zmp_constraint_dm",
            "zmp_constraint_fock",
            "zmp_constraint_overlap",
            "zmp_constraint_mo_coeff",
            "zmp_constraint_mo_occ",
            "zmp_constraint_coords",
            "zmp_constraint_weights",
            "zmp_constraint_cube_size",
            "zmp_constraint_edge_len",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(
                f"{name}: missing ZMP orbital metadata {missing}; move any completed "
                "archive and its sidecars to a backup directory, then regenerate with "
                "--if_continue false --zmp_constraint_metadata true."
            )

        input_cpu = input_cpu.detach().to(device="cpu")
        weight_cpu = weight_cpu.detach().to(device="cpu").reshape(-1)
        if input_cpu.dtype != torch.float64:
            raise ValueError("Full-OV ZMP training requires float64 model inputs.")
        if input_cpu.ndim != 3 or input_cpu.shape[-1] != EDGE_SIZE**3:
            raise ValueError(
                "Gaussian full-OV training requires cube inputs shaped "
                "(grid, feature, cube_sample)."
            )
        if int(np.asarray(data["zmp_constraint_cube_size"]).item()) != EDGE_SIZE**3:
            raise ValueError("Saved ZMP cube size differs from DFT2CC_EDGE_SIZE.")
        saved_edge_len = float(np.asarray(data["zmp_constraint_edge_len"]).item())
        if not np.isclose(saved_edge_len, EDGE_LEN, rtol=0, atol=1e-15):
            raise ValueError("Saved ZMP cube spacing differs from DFT2CC_EDGE_LEN.")

        self.ncenter, self.nfeature, self.ncube = input_cpu.shape
        self.coords_np = np.asarray(
            data["zmp_constraint_coords"], dtype=np.float64
        )
        self.weights_np = np.asarray(
            data["zmp_constraint_weights"], dtype=np.float64
        ).reshape(-1)
        if self.coords_np.shape != (self.ncenter, 3):
            raise ValueError(f"{name}: ZMP centers do not match model inputs.")
        if self.weights_np.shape != (self.ncenter,):
            raise ValueError(f"{name}: ZMP quadrature weights have an invalid shape.")
        if weight_cpu.shape != (self.ncenter,) or not np.allclose(
            weight_cpu.numpy(), self.weights_np, rtol=1e-12, atol=1e-14
        ):
            raise ValueError(f"{name}: model and ZMP quadrature weights differ.")

        from pyscf import gto

        mol = gto.Mole().loads(str(np.asarray(data["zmp_constraint_mol"]).item()))
        dm = np.asarray(data["zmp_constraint_dm"], dtype=np.float64)
        coeff = np.asarray(data["zmp_constraint_mo_coeff"], dtype=np.float64)
        occupation = np.asarray(data["zmp_constraint_mo_occ"], dtype=np.float64)
        fock = np.asarray(data["zmp_constraint_fock"], dtype=np.float64)
        if dm.shape[0] != 1 or coeff.shape[0] != 1 or occupation.shape[0] != 1:
            raise ValueError("Gaussian full-OV training currently supports RKS only.")
        dm, coeff, occupation, fock = dm[0], coeff[0], occupation[0], fock[0]
        if mol.spin != 0 or coeff.shape != (mol.nao, mol.nao):
            raise ValueError(f"{name}: saved reference is not a closed-shell RKS system.")
        if input_cpu.shape[0] != len(self.coords_np):
            raise ValueError(f"{name}: model inputs and saved grid centers differ.")
        if len(occupation) != mol.nao or fock.shape != (mol.nao, mol.nao):
            raise ValueError(f"{name}: saved Fock/orbital dimensions are inconsistent.")
        if not np.all(np.isclose(occupation, 0) | np.isclose(occupation, 2)):
            raise ValueError("ZMP full-OV RKS training requires integer occupations 0/2.")
        overlap = np.asarray(data["zmp_constraint_overlap"], dtype=np.float64)
        if not np.allclose(
            (coeff * occupation) @ coeff.T, dm, rtol=0, atol=1e-7
        ):
            raise ValueError(f"{name}: saved orbitals do not reproduce the ZMP density.")
        if not np.allclose(
            coeff.T @ overlap @ coeff,
            np.eye(mol.nao),
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError(f"{name}: saved orbitals are not overlap-orthonormal.")
        occupied = occupation > 0
        occupied_mask = torch.as_tensor(
            occupied, dtype=torch.bool, device=self.device
        )
        self.coeff = torch.as_tensor(coeff, dtype=self.dtype, device=self.device)
        self.co = self.coeff[:, occupied_mask]
        self.cv = self.coeff[:, ~occupied_mask]
        self.fock0 = torch.as_tensor(fock, dtype=self.dtype, device=self.device)
        self.input = input_cpu.to(device=self.device, dtype=self.dtype)
        self.weights = torch.as_tensor(
            self.weights_np[:, None], dtype=self.dtype, device=self.device
        )

        self.coords = torch.as_tensor(
            self.coords_np, dtype=self.dtype, device=self.device
        )
        axis = (
            torch.arange(EDGE_SIZE, dtype=self.dtype, device=self.device)
            - EDGE_SIZE // 2
        ) * EDGE_LEN
        offsets = torch.stack(
            torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1
        ).reshape(self.ncube, 3)
        self.sample_coords = self.coords[:, None, :] + offsets[None, :, :]
        self.atom_coords = torch.as_tensor(
            mol.atom_coords(), dtype=self.dtype, device=self.device
        )

        pair_indices = {}
        pair_atoms = []
        pair_exponents = []
        self.shells = []
        ao_loc = mol.ao_loc_nr()
        for shell_id in range(mol.nbas):
            atom_id = mol.bas_atom(shell_id)
            angular = mol.bas_angular(shell_id)
            exponents = np.asarray(mol.bas_exp(shell_id), dtype=np.float64)
            radial_ids = []
            for exponent in exponents:
                key = (atom_id, float(exponent))
                if key not in pair_indices:
                    pair_indices[key] = len(pair_atoms)
                    pair_atoms.append(atom_id)
                    pair_exponents.append(exponent)
                radial_ids.append(pair_indices[key])

            powers = [
                (lx, ly, angular - lx - ly)
                for lx in range(angular, -1, -1)
                for ly in range(angular - lx, -1, -1)
            ]
            self.shells.append(
                {
                    "atom": atom_id,
                    "radial_ids": torch.as_tensor(
                        radial_ids, dtype=torch.int64, device=self.device
                    ),
                    "exponents": torch.as_tensor(
                        exponents, dtype=self.dtype, device=self.device
                    ),
                    "coeff": torch.as_tensor(
                        np.ascontiguousarray(mol._libcint_ctr_coeff(shell_id)),
                        dtype=self.dtype,
                        device=self.device,
                    ),
                    "powers": torch.as_tensor(
                        powers, dtype=self.dtype, device=self.device
                    ),
                    "transform": torch.as_tensor(
                        np.ascontiguousarray(gto.cart2sph(angular, normalized=None)),
                        dtype=self.dtype,
                        device=self.device,
                    ),
                    "start": int(ao_loc[shell_id]),
                    "stop": int(ao_loc[shell_id + 1]),
                    "angular": angular,
                }
            )

        self.pair_atoms = torch.as_tensor(
            pair_atoms, dtype=torch.int64, device=self.device
        )
        self.pair_exponents = torch.as_tensor(
            pair_exponents, dtype=self.dtype, device=self.device
        )
        self.radial = torch.empty(
            (self.ncenter, self.ncube, len(pair_atoms)),
            dtype=self.dtype,
            device=self.device,
        )
        self.chain = torch.empty(
            (self.ncenter, self.nfeature, self.ncube, 4),
            dtype=self.dtype,
            device=self.device,
        )

        if self.device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
            tile_bytes = (
                block_size
                * self.ncube
                * (
                    len(pair_atoms) * 3
                    + 4 * mol.nao
                    + self.nfeature * 4
                )
                * torch.tensor([], dtype=self.dtype).element_size()
            )
            if free_bytes < tile_bytes:
                raise MemoryError(
                    f"{name}: one configured GPU tile needs at least "
                    f"{tile_bytes / 2**30:.2f} GiB of additional workspace; "
                    f"only {free_bytes / 2**30:.2f} GiB is currently free."
                )

        self._build_radial_cache()
        self._build_chain_cache(mol, dm, input_cpu, input_tolerance)
        del self.coords_np, self.weights_np

    def _build_radial_cache(self):
        atom_coords = self.atom_coords.index_select(0, self.pair_atoms)
        for start in range(0, self.ncenter, self.block_size):
            stop = min(start + self.block_size, self.ncenter)
            delta = (
                self.sample_coords[start:stop, :, None, :]
                - atom_coords[None, None, :, :]
            )
            distance_squared = torch.sum(delta * delta, dim=-1)
            self.radial[start:stop] = torch.exp(
                -distance_squared * self.pair_exponents[None, None, :]
            )

    def _build_chain_cache(self, mol, dm, input_cpu, input_tolerance):
        from pyscf.dft import numint

        from cc2cc.utils.Grids import GridCube

        cube_axis = (
            np.arange(EDGE_SIZE, dtype=np.float64) - EDGE_SIZE // 2
        ) * EDGE_LEN
        offsets = np.stack(
            np.meshgrid(cube_axis, cube_axis, cube_axis, indexing="ij"), axis=-1
        )
        grid = SimpleNamespace(
            mol=mol,
            input_level=self.nfeature,
            cube_type="cube",
            cube_size=self.ncube,
            cutoff=1e-15,
        )
        ni = numint.NumInt()
        for start in range(0, self.ncenter, self.block_size):
            stop = min(start + self.block_size, self.ncenter)
            cube_coords = (
                self.coords_np[start:stop, None, None, None, :]
                + offsets[None, :, :, :, :]
            )
            cube = GridCube(cube_coords, grid)
            features, chain, _ = cube.gen_cube_rho_rks(ni, dm, ao_deriv=1)
            reference = input_cpu[start:stop].numpy()
            if not np.allclose(
                features, reference, rtol=input_tolerance, atol=1e-10
            ):
                difference = float(np.max(np.abs(features - reference)))
                raise ValueError(
                    f"{self.name}: regenerated PySCF features differ from the "
                    f"training inputs (max abs error {difference:.3e})."
                )
            chain = np.ascontiguousarray(chain.transpose(2, 0, 3, 1))
            self.chain[start:stop] = torch.as_tensor(
                chain, dtype=self.dtype, device=self.device
            )
