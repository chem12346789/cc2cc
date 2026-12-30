"""GPU-backed DFT grids for cc2cc.

This module mirrors :mod:`cc2cc.utils.Grids` but imports the grid and
numerical-integration implementation from ``gpu4pyscf`` instead of ``pyscf``.
It is intentionally kept separate from the CPU implementation so callers can
opt in to GPU4PySCF explicitly.
"""

from __future__ import annotations

import copy
import ctypes
import inspect

import cupy as cp
import numpy as np
import torch
from pyscf import __config__
from pyscf.gto.eval_gto import CUTOFF
from gpu4pyscf.dft import gen_grid, numint, radi
from gpu4pyscf.dft.numint import _GDFTOpt
from gpu4pyscf.dft.gen_grid import ALIGNMENT_UNIT, BLKSIZE, NBINS, libgdft
from gpu4pyscf.lib.cupy_helper import asarray, take_last2d

from cc2cc.utils.helper.chemistry.wb97xv_features import (
    eval_wb97xv_cube_components,
    normalize_baseline_name,
)
from cc2cc.utils.helper.runtime.env_var import CUBE_MIDDLE, EDGE_LEN, EDGE_SIZE

GridsGPU = gen_grid.Grids
OCCDROP = getattr(__config__, "dft_numint_occdrop", 1e-12)
SWITCH_SIZE = getattr(__config__, "dft_numint_switch_size", 800)
_CUBE_OFFSET_CACHE: dict[tuple, cp.ndarray] = {}
_EVAL_AO_HAS_SCREENING_INFO = (
    "screening_info" in inspect.signature(numint.eval_ao).parameters
)


def _resolve_prune(prune):
    if prune is None or prune == "none":
        return None
    if prune == "nwchem":
        return gen_grid.nwchem_prune
    if prune == "treutler":
        return gen_grid.treutler_prune
    if callable(prune):
        return prune
    raise ValueError(f"Unsupported grid prune scheme: {prune}")


def get_cached_gdftopt(grids, mol):
    """Cache only the integration optimizer, not the memory-heavy J/K objects."""
    key = (
        cp.cuda.Device().id, mol.cart, mol.charge, mol.spin,
        mol._atm.tobytes(), mol._bas.tobytes(), mol._env.tobytes(),
    )
    if getattr(grids, "_model_gdftopt_key", None) != key:
        opt = _GDFTOpt.from_mol(mol)
        sorted_mol = opt._sorted_mol
        ao_loc = sorted_mol.ao_loc_nr()
        opt._screen_atm = cp.asarray(sorted_mol._atm, dtype=np.int32)
        opt._screen_bas = cp.asarray(sorted_mol._bas, dtype=np.int32)
        opt._screen_env = cp.asarray(sorted_mol._env, dtype=np.float64)
        opt._ao_dims = ao_loc[1:] - ao_loc[:-1]
        opt._ao_seg_idx = np.split(
            np.arange(int(ao_loc[-1]), dtype=np.int32), ao_loc[1:-1]
        )
        grids._model_gdftopt = opt
        grids._model_gdftopt_key = key
    return grids._model_gdftopt


def eval_xc_eff_gpu(modeldict, rho_cube, weights, weight_response=False):
    """Use stream-aware DLPack exchange without staging through host memory."""
    rho_tensor = torch.utils.dlpack.from_dlpack(rho_cube)
    weight_tensor = torch.utils.dlpack.from_dlpack(weights)
    outputs = modeldict.eval_xc_eff(
        rho_tensor, weight_tensor,
        weight_response=weight_response, return_tensors=True,
    )
    return tuple(cp.from_dlpack(output) for output in outputs)


def iterate_grid_segments(mol, grids, nao, deriv, max_memory):
    """Iterate grid blocks using GPU4PySCF grid arrays.

    The yielded ``coords`` and ``weight`` objects keep the backend used by
    ``grids`` (normally CuPy for GPU4PySCF grids).
    """
    ngrids = grids.coords.shape[0]
    if ngrids == 0:
        return
    comp = (deriv + 1) * (deriv + 2) * (deriv + 3) // 6
    unit = ALIGNMENT_UNIT
    cube_size = max(int(getattr(grids, "cube_size", 1)), 1)
    denom = max((comp + 1) * max(nao, 1) * 8 * unit, 1)
    raw_units = int(max_memory * 1e6 / denom)
    max_grid_units = (ngrids + unit - 1) // unit
    max_int32_units = max(
        1, int(1_800_000_000 // max(comp * max(nao, 1) * cube_size * unit, 1))
    )
    blksize = max(1, min(raw_units, max_grid_units, max_int32_units)) * unit
    if nao > SWITCH_SIZE:
        # Keep spatial AO screening tiles localized; nr_model packs tiles into super-batches.
        blksize = min(blksize, numint.MIN_BLK_SIZE)

    for ip0 in range(0, ngrids, blksize):
        ip1 = min(ip0 + blksize, ngrids)
        coords = grids.coords[ip0:ip1]
        weight = grids.weights[ip0:ip1]
        yield weight, coords


def screen_cube_shells(gridcube, opt, cutoff=CUTOFF):
    """Identify AO shells non-negligible on a cube block; return None for dense."""
    if opt is None or gridcube.mol is not opt._sorted_mol or opt._sorted_mol.nao <= 128:
        return None
    ncube = len(gridcube.coords)
    if ncube == 0:
        return None
    nbas = len(opt._ao_dims)
    block_size = numint.MIN_BLK_SIZE
    nblocks = (ncube + block_size - 1) // block_size
    non0shl_mask = cp.zeros((nblocks, nbas), dtype=np.int8)
    coords_f = cp.asarray(gridcube.coords, dtype=np.float64, order="F")
    stream = cp.cuda.get_current_stream()
    libgdft.GDFTscreen_index(
        ctypes.cast(stream.ptr, ctypes.c_void_p),
        ctypes.cast(non0shl_mask.data.ptr, ctypes.c_void_p),
        ctypes.c_double(np.log(cutoff)),
        ctypes.cast(coords_f.data.ptr, ctypes.c_void_p),
        ctypes.c_int(ncube),
        ctypes.c_int(block_size),
        ctypes.cast(opt._screen_atm.data.ptr, ctypes.c_void_p),
        ctypes.c_int(len(opt._screen_atm)),
        ctypes.cast(opt._screen_bas.data.ptr, ctypes.c_void_p),
        ctypes.c_int(len(opt._screen_bas)),
        ctypes.cast(opt._screen_env.data.ptr, ctypes.c_void_p),
    )
    shl_active_gpu = cp.any(non0shl_mask != 0, axis=0)
    n_active = int(cp.count_nonzero(shl_active_gpu))
    if n_active == 0:
        return (
            cp.empty(0, dtype=np.int32),
            cp.empty(0, dtype=np.int32),
            np.zeros(len(opt.l_ctr_offsets), dtype=np.int32),
            cp.zeros(1, dtype=np.int32),
        )
    if n_active >= int(0.9 * nbas):
        return None
    shl_active_cpu = shl_active_gpu.get()
    non0shl_cpu = np.flatnonzero(shl_active_cpu).astype(np.int32)
    l_ctr = opt.l_ctr_offsets
    counts = [
        int(np.count_nonzero(shl_active_cpu[p0:p1]))
        for p0, p1 in zip(l_ctr[:-1], l_ctr[1:])
    ]
    ctr_offsets_slice = np.ascontiguousarray(
        np.append(np.int32(0), np.cumsum(counts, dtype=np.int32)), dtype=np.int32
    )
    idx_cpu = np.hstack([opt._ao_seg_idx[s] for s in non0shl_cpu]).astype(np.int32)
    ao_loc_cpu = np.append(np.int32(0), opt._ao_dims[non0shl_cpu]).cumsum(dtype=np.int32)
    return (
        cp.asarray(idx_cpu, dtype=np.int32),
        cp.asarray(non0shl_cpu, dtype=np.int32),
        ctr_offsets_slice,
        cp.asarray(ao_loc_cpu, dtype=np.int32),
    )


def iterate_grid_response_segments(mol, grids, nao, deriv, max_memory):
    """Atom-centered GPU blocks with Becke-weight nuclear derivatives."""
    from gpu4pyscf.hessian.rks import get_dweight_dA

    if (
        getattr(grids, "atm_idx", None) is None
        or getattr(grids, "quadrature_weights", None) is None
    ):
        raise ValueError("GPU grid response requires atom indices and quadrature weights")

    for atom in range(mol.natm):
        indices = cp.flatnonzero(grids.atm_idx == atom)
        atom_grid = copy.copy(grids)
        atom_grid.coords = grids.coords[indices]
        atom_grid.weights = grids.weights[indices]
        atom_grid.atm_idx = grids.atm_idx[indices]
        atom_grid.quadrature_weights = grids.quadrature_weights[indices]
        start = 0
        for weights, coords in iterate_grid_segments(
            mol, atom_grid, nao, deriv, max_memory
        ):
            stop = start + len(weights)
            block_grid = copy.copy(atom_grid)
            block_grid.coords = coords
            block_grid.weights = weights
            block_grid.atm_idx = atom_grid.atm_idx[start:stop]
            block_grid.quadrature_weights = atom_grid.quadrature_weights[start:stop]
            yield atom, weights, coords, get_dweight_dA(mol, block_grid)
            start = stop


def rho_evaluator(
    ni: numint.NumInt,
    mol,
    ao,
    dms,
    non0tab=None,
    xctype="LDA",
    hermi=0,
    with_lapl=True,
    ao_idx=None,
):
    """Evaluate density with GPU4PySCF ``NumInt``."""
    mo_coeff = getattr(dms, "mo_coeff", None)
    if mo_coeff is not None:
        if ao_idx is not None:
            mo_coeff = cp.take(mo_coeff, ao_idx, axis=0)
        return ni.eval_rho2(
            mol, ao, mo_coeff, dms.mo_occ, non0tab, xctype, with_lapl
        )
    dm_eval = (
        take_last2d(cp.ascontiguousarray(cp.asarray(dms)), ao_idx)
        if ao_idx is not None
        else dms
    )
    return ni.eval_rho(mol, ao, dm_eval, non0tab, xctype, hermi, with_lapl)


def gen_cube_cp(coords):
    """Generate full cube coordinates around every grid point on GPU."""
    key = (cp.cuda.Device().id, coords.dtype.str, EDGE_SIZE, EDGE_LEN)
    offsets = _CUBE_OFFSET_CACHE.get(key)
    if offsets is None:
        idx = cp.arange(EDGE_SIZE, dtype=coords.dtype) - CUBE_MIDDLE
        ii, jj, kk = cp.meshgrid(idx, idx, idx, indexing="ij")
        offsets = (
            cp.stack((ii.ravel(), jj.ravel(), kk.ravel()), axis=1)[cp.newaxis, :, :]
            * EDGE_LEN
        )
        _CUBE_OFFSET_CACHE[key] = offsets
    coor_flat = coords[:, cp.newaxis, :] + offsets
    return coor_flat.reshape((-1, EDGE_SIZE, EDGE_SIZE, EDGE_SIZE, 3))


def gen_cube5_cp(coords):
    """Generate the five-point cube representation around every grid point on GPU."""
    key = (cp.cuda.Device().id, coords.dtype.str, "cube5", EDGE_LEN)
    offsets = _CUBE_OFFSET_CACHE.get(key)
    if offsets is None:
        points = cp.array(
            [(0, 0, 0), (0, 2, 2), (1, 1, 1), (2, 2, 0), (2, 0, 2)],
            dtype=coords.dtype,
        )
        offsets = ((points - CUBE_MIDDLE) * EDGE_LEN)[cp.newaxis, :, :]
        _CUBE_OFFSET_CACHE[key] = offsets
    return coords[:, cp.newaxis, :] + offsets


def gen_cube_njit(coords, coor_cube):
    """CPU-compatible signature that writes cube coordinates in-place."""
    coor_cube[...] = gen_cube_cp(coords)


def gen_cube5_njit(coords, coor_cube):
    """CPU-compatible signature that writes five-point coordinates in-place."""
    coor_cube[...] = gen_cube5_cp(coords)


class Grid(GridsGPU):
    """GPU4PySCF-backed version of :class:`cc2cc.utils.Grids.Grid`."""

    def __init__(
        self,
        mol,
        level,
        input_level=4,
        cube_type="cube",
        cube_size=EDGE_SIZE**3,
        prune=None,
        feature_xc="b3lyp",
    ):
        super().__init__(mol)

        self.level = level
        self.feature_xc = normalize_baseline_name(feature_xc)
        if self.feature_xc == "wb97x_v" and input_level != 4:
            raise ValueError("wb97x_v cube features require input_level == 4.")
        self.input_level = input_level
        self.cube_type = cube_type
        self.cube_size = cube_size

        # Set default parameters, please refer to pyscf.dft.gen_grid.Grids for details.
        self.radi_method = radi.gauss_chebyshev
        self.becke_scheme = gen_grid.original_becke
        self.atomic_radii = None
        self.radii_adjust = None
        self.prune = _resolve_prune(prune)
        self.build(with_non0tab=False, sort_grids=True)

        self.opt = None

    def gen_cube(self, mol, dms, coords):
        """Generate cube coordinates with GPU AO/rho contractions."""
        coords = asarray(coords)

        if self.cube_type == "center":
            coor_cube = coords.copy().reshape((len(coords), 1, 3))
        elif self.cube_type == "cube":
            coor_cube = gen_cube_cp(coords)
        elif self.cube_type == "cube5":
            coor_cube = gen_cube5_cp(coords)
        else:
            raise ValueError("Unknown cube type.")

        return GridCube(coor_cube, self, mol)


def eval_cube_ao_and_rho(
    mol,
    coords,
    ni: numint.NumInt,
    dms,
    opt,
    *,
    unrestricted: bool,
    ao_deriv=1,
    ao_buffer=None,
    shell_slice=None,
    profile=None,
):
    """Evaluate cube AO values and spin density for a single spatial tile."""
    ncube = len(coords)
    comp = (ao_deriv + 1) * (ao_deriv + 2) * (ao_deriv + 3) // 6
    if shell_slice is None:
        ao_idx = None
        ao_value = numint.eval_ao(
            mol, coords, deriv=ao_deriv, transpose=False, gdftopt=opt, out=ao_buffer
        )
    else:
        ao_idx, non0shl_idx, ctr_offsets_slice, ao_loc_slice = shell_slice
        nao_sub = int(len(ao_idx))
        if nao_sub == 0:
            ao_value = cp.empty((comp, 0, ncube), dtype=cp.float64)
            if profile is not None:
                profile.mark("AO evaluation")
            rho = (
                cp.zeros((2, 4, ncube), dtype=cp.float64)
                if unrestricted
                else cp.zeros((4, ncube), dtype=cp.float64)
            )
            if profile is not None:
                profile.mark("density")
            return ao_value, rho, ao_idx
        if _EVAL_AO_HAS_SCREENING_INFO:
            ao_value = numint.eval_ao(
                mol,
                coords,
                deriv=ao_deriv,
                screening_info=(
                    nao_sub,
                    non0shl_idx,
                    ao_loc_slice,
                    ctr_offsets_slice,
                ),
                transpose=False,
                gdftopt=opt,
                out=ao_buffer,
            )
        else:
            ao_value = numint.eval_ao(
                mol,
                coords,
                deriv=ao_deriv,
                shls_slice=non0shl_idx,
                nao_slice=nao_sub,
                ao_loc_slice=ao_loc_slice,
                ctr_offsets_slice=ctr_offsets_slice,
                transpose=False,
                gdftopt=opt,
                out=ao_buffer,
            )
    if profile is not None:
        profile.mark("AO evaluation")

    if unrestricted:
        dma, dmb = dms
        rho = cp.empty((2, 4, ncube), dtype=cp.float64)
        rho[0] = rho_evaluator(
            ni, mol, ao_value[:4], dma, xctype="GGA", ao_idx=ao_idx
        )
        rho[1] = rho_evaluator(
            ni, mol, ao_value[:4], dmb, xctype="GGA", ao_idx=ao_idx
        )
    else:
        rho = rho_evaluator(
            ni, mol, ao_value[:4], dms, xctype="GGA", ao_idx=ao_idx
        )
    if profile is not None:
        profile.mark("density")
    return ao_value, rho, ao_idx


def eval_cube_xc_components(
    ni: numint.NumInt,
    rho,
    input_level: int,
    number_of_cube: int,
    cube_size: int,
    *,
    unrestricted: bool,
    feature_xc: str = "b3lyp",
    profile=None,
):
    """Evaluate Libxc component features and potentials on a cube super-batch."""
    feature_xc = normalize_baseline_name(feature_xc)
    if feature_xc == "wb97x_v":
        if input_level != 4:
            raise ValueError("wb97x_v cube features require input_level == 4.")
        input_mat, vxc_mat = eval_wb97xv_cube_components(
            rho, unrestricted=unrestricted
        )
    else:
        ncube = number_of_cube * cube_size
        allocation_start = profile.start_host_timer() if profile is not None else None
        input_mat = cp.zeros((input_level, ncube), dtype=cp.float64)
        if unrestricted:
            vxc_mat = cp.zeros((input_level, 2, 4, ncube), dtype=cp.float64)
            rho_lda = cp.empty((2, 1, ncube), dtype=cp.float64)
            rho_lda[0] = rho[0, 0]
            rho_lda[1] = rho[1, 0]
            rho0 = rho[0, 0] + rho[1, 0]
        else:
            vxc_mat = cp.zeros((input_level, 4, ncube), dtype=cp.float64)
            rho_lda = rho[0]
            rho0 = rho[0]
        if profile is not None:
            profile.record_host_time("input-buffer allocation", allocation_start)

        exc_lda, vxc_lda = ni.eval_xc_eff("LDA,", rho_lda, xctype="LDA")[:2]
        input_mat[0] = exc_lda.reshape(-1) * rho0
        if unrestricted:
            vxc_mat[0, :, 0:1, :] = vxc_lda
        else:
            vxc_mat[0, 0:1, :] = vxc_lda

        exc_vwn, vxc_vwn = ni.eval_xc_eff(",VWN3", rho_lda, xctype="LDA")[:2]
        input_mat[1] = exc_vwn.reshape(-1) * rho0
        if unrestricted:
            vxc_mat[1, :, 0:1, :] = vxc_vwn
        else:
            vxc_mat[1, 0:1, :] = vxc_vwn

        exc_b88, vxc_b88 = ni.eval_xc_eff("B88,", rho, xctype="GGA")[:2]
        input_mat[2] = exc_b88.reshape(-1) * rho0
        vxc_mat[2] = vxc_b88

        exc_lyp, vxc_lyp = ni.eval_xc_eff(",LYP", rho, xctype="GGA")[:2]
        input_mat[3] = exc_lyp.reshape(-1) * rho0
        vxc_mat[3] = vxc_lyp

        if input_level > 4:
            exc_pbec, vxc_pbec = ni.eval_xc_eff("PBE,", rho, xctype="GGA")[:2]
            input_mat[4] = exc_pbec.reshape(-1) * rho0
            vxc_mat[4] = vxc_pbec

        if input_level > 5:
            exc_pbex, vxc_pbex = ni.eval_xc_eff(",PBE", rho, xctype="GGA")[:2]
            input_mat[5] = exc_pbex.reshape(-1) * rho0
            vxc_mat[5] = vxc_pbex

        if input_level > 6:
            exc_tfk, vxc_tfk = ni.eval_xc_eff("GGA_K_TFVW", rho, xctype="GGA")[:2]
            input_mat[6] = exc_tfk.reshape(-1) * rho0
            vxc_mat[6] = vxc_tfk

    if profile is not None:
        profile.mark("component XC")
    input_mat = input_mat.reshape((input_level, number_of_cube, cube_size)).transpose(
        1, 0, 2
    )
    if unrestricted:
        vxc_mat = vxc_mat.reshape((input_level, 2, 4, number_of_cube, cube_size))
    else:
        vxc_mat = vxc_mat.reshape((input_level, 4, number_of_cube, cube_size))
    if profile is not None:
        profile.mark("cube reshape")
    return input_mat, vxc_mat


class GridCube:
    """Cube grids whose coordinates are stored as CuPy arrays for GPU4PySCF."""

    def __init__(self, coords, grid: Grid, mol):
        self.number_of_cube = len(coords)
        self.input_level = grid.input_level
        self.feature_xc = getattr(grid, "feature_xc", "b3lyp")
        self.cube_type = grid.cube_type
        self.cube_size = grid.cube_size
        self.coords = asarray(coords).reshape((-1, 3))
        self.mol = mol
        self.cutoff = grid.cutoff
        self.opt = grid.opt
        self.ao_idx = None

    def gen_cube_rho_rks(
        self,
        ni: numint.NumInt,
        dms,
        ao_deriv=1,
        profile=None,
        ao_buffer=None,
        shell_slice=None,
    ):
        """Generate RKS cube densities and XC inputs on the GPU."""
        ao_value, rho, ao_idx = eval_cube_ao_and_rho(
            self.mol,
            self.coords,
            ni,
            dms,
            self.opt,
            unrestricted=False,
            ao_deriv=ao_deriv,
            ao_buffer=ao_buffer,
            shell_slice=shell_slice,
            profile=profile,
        )
        self.ao_idx = ao_idx
        input_mat, vxc_mat = eval_cube_xc_components(
            ni,
            rho,
            self.input_level,
            self.number_of_cube,
            self.cube_size,
            unrestricted=False,
            feature_xc=self.feature_xc,
            profile=profile,
        )
        return input_mat, vxc_mat, ao_value

    def gen_cube_rho_uks(
        self,
        ni: numint.NumInt,
        dms,
        ao_deriv=1,
        profile=None,
        ao_buffer=None,
        shell_slice=None,
    ):
        """Generate UKS cube densities and XC inputs on the GPU."""
        ao_value, rho, ao_idx = eval_cube_ao_and_rho(
            self.mol,
            self.coords,
            ni,
            dms,
            self.opt,
            unrestricted=True,
            ao_deriv=ao_deriv,
            ao_buffer=ao_buffer,
            shell_slice=shell_slice,
            profile=profile,
        )
        self.ao_idx = ao_idx
        input_mat, vxc_mat = eval_cube_xc_components(
            ni,
            rho,
            self.input_level,
            self.number_of_cube,
            self.cube_size,
            unrestricted=True,
            feature_xc=self.feature_xc,
            profile=profile,
        )
        return input_mat, vxc_mat, ao_value


GridGPU = Grid

__all__ = [
    "GridGPU",
    "eval_cube_ao_and_rho",
    "eval_cube_xc_components",
]
