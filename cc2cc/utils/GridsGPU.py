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
import math

import cupy as cp
import numpy as np
import torch
from pyscf import __config__
from pyscf.gto.eval_gto import CUTOFF
from gpu4pyscf.dft import gen_grid, numint, radi
from gpu4pyscf.dft.numint import _GDFTOpt
from gpu4pyscf.dft.gen_grid import ALIGNMENT_UNIT, BLKSIZE, NBINS, libgdft
from gpu4pyscf.lib.cupy_helper import asarray, tag_array, take_last2d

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
_CUBE_COMPONENT_SPECS = (
    ("LDA,", "LDA"),
    (",VWN3", "LDA"),
    ("B88,", "GGA"),
    (",LYP", "GGA"),
    ("PBE,", "GGA"),
    (",PBE", "GGA"),
    ("GGA_K_TFVW", "GGA"),
)
_RKS_SIGMA_KERNEL = None
_UKS_SIGMA_KERNEL = None


def _get_rks_sigma_kernel():
    global _RKS_SIGMA_KERNEL
    if _RKS_SIGMA_KERNEL is None:
        _RKS_SIGMA_KERNEL = cp.ElementwiseKernel(
            "float64 gx, float64 gy, float64 gz",
            "float64 sigma",
            "sigma = gx * gx + gy * gy + gz * gz",
            "cc2cc_rks_sigma",
        )
    return _RKS_SIGMA_KERNEL


def _get_uks_sigma_kernel():
    global _UKS_SIGMA_KERNEL
    if _UKS_SIGMA_KERNEL is None:
        _UKS_SIGMA_KERNEL = cp.ElementwiseKernel(
            "float64 gax, float64 gay, float64 gaz, "
            "float64 gbx, float64 gby, float64 gbz",
            "raw float64 sigma3",
            """
            sigma3[i * 3 + 0] = gax * gax + gay * gay + gaz * gaz;
            sigma3[i * 3 + 1] = gax * gbx + gay * gby + gaz * gbz;
            sigma3[i * 3 + 2] = gbx * gbx + gby * gby + gbz * gbz;
            """,
            "cc2cc_uks_sigma",
        )
    return _UKS_SIGMA_KERNEL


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


def _tile_blksize(ngrids, nao, deriv, max_memory, cube_size):
    comp = (deriv + 1) * (deriv + 2) * (deriv + 3) // 6
    unit = ALIGNMENT_UNIT
    cube_size = max(int(cube_size), 1)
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
    return blksize


def iterate_grid_segments(mol, grids, nao, deriv, max_memory):
    """Iterate grid blocks using GPU4PySCF grid arrays.

    The yielded ``coords`` and ``weight`` objects keep the backend used by
    ``grids`` (normally CuPy for GPU4PySCF grids).
    """
    ngrids = grids.coords.shape[0]
    if ngrids == 0:
        return
    blksize = _tile_blksize(
        ngrids, nao, deriv, max_memory, getattr(grids, "cube_size", 1)
    )

    for ip0 in range(0, ngrids, blksize):
        ip1 = min(ip0 + blksize, ngrids)
        coords = grids.coords[ip0:ip1]
        weight = grids.weights[ip0:ip1]
        yield weight, coords


def _factor_atom_block_dm(dm_gpu, mol, opt):
    """Factor strictly atom-block-diagonal density matrices (e.g. minao dm0) in O(N_atm)."""
    if mol is None or dm_gpu.ndim != 2:
        return None, None
    slices = mol.aoslice_by_atom()
    diag_norm2 = cp.zeros((), dtype=cp.float64)
    for _, _, p0, p1 in slices:
        blk = dm_gpu[p0:p1, p0:p1]
        diag_norm2 += cp.sum(blk * blk)
    tot_norm2 = cp.vdot(dm_gpu.ravel(), dm_gpu.ravel())
    diag_val = float(diag_norm2)
    if float(tot_norm2 - diag_norm2) > 1e-24 * max(diag_val, 1.0):
        return None, None

    pos_blocks = []
    neg_blocks = []
    n_pos = 0
    n_neg = 0
    for _, _, p0, p1 in slices:
        blk = dm_gpu[p0:p1, p0:p1].get()
        blk = 0.5 * (blk + blk.T)
        vals, vecs = np.linalg.eigh(blk)
        pos = vals > 1e-14
        neg = vals < -1e-14
        if np.any(pos):
            c = vecs[:, pos] * np.sqrt(vals[pos])
            pos_blocks.append((p0, p1, c))
            n_pos += c.shape[1]
        if np.any(neg):
            c = vecs[:, neg] * np.sqrt(-vals[neg])
            neg_blocks.append((p0, p1, c))
            n_neg += c.shape[1]

    nao = dm_gpu.shape[0]
    if n_pos + n_neg == 0 or 4 * (n_pos + n_neg) >= nao:
        return None, None

    cpos_cpu = np.zeros((nao, n_pos), dtype=np.float64)
    col = 0
    for p0, p1, c in pos_blocks:
        w = c.shape[1]
        cpos_cpu[p0:p1, col : col + w] = c
        col += w
    cpos = cp.ascontiguousarray(
        opt.sort_orbitals(cp.asarray(cpos_cpu, dtype=cp.float64), axis=[0])
    )
    cneg = None
    if n_neg > 0:
        cneg_cpu = np.zeros((nao, n_neg), dtype=np.float64)
        col = 0
        for p0, p1, c in neg_blocks:
            w = c.shape[1]
            cneg_cpu[p0:p1, col : col + w] = c
            col += w
        cneg = cp.ascontiguousarray(
            opt.sort_orbitals(cp.asarray(cneg_cpu, dtype=cp.float64), axis=[0])
        )
    return cpos, cneg


def _prepare_single_density(dm, mo_coeff, mo_occ, opt, *, mol=None, hermi=1):
    dm_raw = cp.asarray(dm, dtype=cp.float64)
    dm_sorted = cp.ascontiguousarray(opt.sort_orbitals(dm_raw, axis=[0, 1]))
    if mo_coeff is not None and mo_occ is not None:
        mo_c = cp.asarray(opt.sort_orbitals(cp.asarray(mo_coeff, dtype=cp.float64), axis=[0]))
        occ = cp.asarray(mo_occ, dtype=cp.float64)
        pos = occ > 0
        neg = occ < 0
        cpos = cp.ascontiguousarray(mo_c[:, pos] * cp.sqrt(occ[pos]))
        cneg = (
            cp.ascontiguousarray(mo_c[:, neg] * cp.sqrt(-occ[neg]))
            if bool(cp.any(neg))
            else None
        )
        return tag_array(dm_sorted, mo_coeff=mo_c, mo_occ=occ, _cpos=cpos, _cneg=cneg)
    if mo_coeff is not None:
        mo_c = opt.sort_orbitals(cp.asarray(mo_coeff, dtype=cp.float64), axis=[0])
        return tag_array(dm_sorted, mo_coeff=mo_c, mo_occ=mo_occ, _cpos=None, _cneg=None)
    cpos = None
    cneg = None
    if hermi == 1 and mol is not None:
        cpos, cneg = _factor_atom_block_dm(dm_raw, mol, opt)
    return tag_array(dm_sorted, mo_coeff=None, mo_occ=None, _cpos=cpos, _cneg=cneg)


def prepare_density_factors(dms, opt, *, unrestricted: bool, mol=None, hermi: int = 1):
    """Sort density matrices into ``opt._sorted_mol`` order and factor low-rank DMs."""
    mo_coeff = getattr(dms, "mo_coeff", None)
    mo_occ = getattr(dms, "mo_occ", None)
    if unrestricted:
        dma, dmb = dms
        if mo_coeff is not None and mo_occ is not None:
            return (
                _prepare_single_density(dma, mo_coeff[0], mo_occ[0], opt, mol=mol, hermi=hermi),
                _prepare_single_density(dmb, mo_coeff[1], mo_occ[1], opt, mol=mol, hermi=hermi),
            )
        return (
            _prepare_single_density(dma, None, None, opt, mol=mol, hermi=hermi),
            _prepare_single_density(dmb, None, None, opt, mol=mol, hermi=hermi),
        )
    return _prepare_single_density(dms, mo_coeff, mo_occ, opt, mol=mol, hermi=hermi)


def _expand_cube_coords(coords, cube_type):
    if cube_type == "center":
        return coords.reshape((-1, 3))
    if cube_type == "cube":
        return gen_cube_cp(coords).reshape((-1, 3))
    if cube_type == "cube5":
        return gen_cube5_cp(coords).reshape((-1, 3))
    raise ValueError("Unknown cube type.")


def precompute_cube_shell_cache(grids, opt, blksize, *, ao_deriv=1, cutoff=CUTOFF):
    """Batch shell screening across all grid tiles to avoid per-tile GPU syncs."""
    if opt is None or opt._sorted_mol.nao <= 128:
        return {}
    ngrids = grids.coords.shape[0]
    if ngrids == 0:
        return {}
    cache = {}
    cube_type = getattr(grids, "cube_type", "cube")
    cube_size = max(int(getattr(grids, "cube_size", 1)), 1)
    nbas = len(opt._ao_dims)
    l_ctr = opt.l_ctr_offsets
    dense_thresh = int(0.9 * nbas)
    empty_entry = (
        cp.empty(0, dtype=np.int32),
        cp.empty(0, dtype=np.int32),
        np.zeros(len(l_ctr), dtype=np.int32),
        cp.zeros(1, dtype=np.int32),
    )
    log_cutoff = ctypes.c_double(np.log(cutoff))
    stream_ptr = ctypes.cast(cp.cuda.get_current_stream().ptr, ctypes.c_void_p)
    atm_ptr = ctypes.cast(opt._screen_atm.data.ptr, ctypes.c_void_p)
    bas_ptr = ctypes.cast(opt._screen_bas.data.ptr, ctypes.c_void_p)
    env_ptr = ctypes.cast(opt._screen_env.data.ptr, ctypes.c_void_p)
    n_atm = ctypes.c_int(len(opt._screen_atm))
    n_bas = ctypes.c_int(len(opt._screen_bas))

    n_full = ngrids // blksize
    if n_full > 0:
        ncube_tile = blksize * cube_size
        sub_blk = math.gcd(ncube_tile, numint.MIN_BLK_SIZE)
        sub_per_tile = ncube_tile // sub_blk
        chunk_tiles = max(1, int(128_000_000 // max(ncube_tile * 3 * 8, 1)))
        for t0 in range(0, n_full, chunk_tiles):
            t1 = min(t0 + chunk_tiles, n_full)
            k = t1 - t0
            coords_chunk = asarray(grids.coords[t0 * blksize : t1 * blksize])
            cube_coords = _expand_cube_coords(coords_chunk, cube_type)
            coords_f = cp.asarray(cube_coords, dtype=cp.float64, order="F")
            n_pts = k * ncube_tile
            non0shl_mask = cp.zeros((k * sub_per_tile, nbas), dtype=np.int8)
            libgdft.GDFTscreen_index(
                stream_ptr,
                ctypes.cast(non0shl_mask.data.ptr, ctypes.c_void_p),
                log_cutoff,
                ctypes.cast(coords_f.data.ptr, ctypes.c_void_p),
                ctypes.c_int(n_pts),
                ctypes.c_int(sub_blk),
                atm_ptr,
                n_atm,
                bas_ptr,
                n_bas,
                env_ptr,
            )
            tile_active_gpu = cp.any(
                non0shl_mask.reshape(k, sub_per_tile, nbas) != 0, axis=1
            )
            non0_counts = cp.zeros(k, dtype=np.int32)
            ctr_cols = [non0_counts]
            for p0, p1 in zip(l_ctr[:-1], l_ctr[1:]):
                non0_counts = non0_counts + cp.count_nonzero(
                    tile_active_gpu[:, p0:p1], axis=1
                ).astype(np.int32)
                ctr_cols.append(non0_counts)
            ctr_offsets_cpu = cp.stack(ctr_cols, axis=1).get()
            active_counts_cpu = ctr_offsets_cpu[:, -1]
            active_sections = np.cumsum(active_counts_cpu, dtype=np.int32)[:-1]
            active_shl_cpu = cp.where(tile_active_gpu)[1].astype(np.int32).get()
            shl_lists = np.split(active_shl_cpu, active_sections)

            sparse_tiles = []
            idx_parts = []
            shl_parts = []
            loc_parts = []
            for local_i, non0shl_cpu in enumerate(shl_lists):
                tile_idx = t0 + local_i
                n_active = len(non0shl_cpu)
                if n_active == 0:
                    cache[(ao_deriv, tile_idx)] = empty_entry
                elif n_active >= dense_thresh:
                    cache[(ao_deriv, tile_idx)] = None
                else:
                    idx_cpu = np.hstack([opt._ao_seg_idx[s] for s in non0shl_cpu]).astype(
                        np.int32
                    )
                    loc_cpu = np.append(
                        np.int32(0), opt._ao_dims[non0shl_cpu]
                    ).cumsum(dtype=np.int32)
                    sparse_tiles.append(
                        (tile_idx, np.ascontiguousarray(ctr_offsets_cpu[local_i], dtype=np.int32))
                    )
                    idx_parts.append(idx_cpu)
                    shl_parts.append(non0shl_cpu)
                    loc_parts.append(loc_cpu)

            if sparse_tiles:
                idx_sec = np.cumsum([len(x) for x in idx_parts])[:-1]
                shl_sec = np.cumsum([len(x) for x in shl_parts])[:-1]
                loc_sec = np.cumsum([len(x) for x in loc_parts])[:-1]
                idx_gpus = cp.split(cp.asarray(np.hstack(idx_parts), dtype=np.int32), idx_sec)
                shl_gpus = cp.split(cp.asarray(np.hstack(shl_parts), dtype=np.int32), shl_sec)
                loc_gpus = cp.split(cp.asarray(np.hstack(loc_parts), dtype=np.int32), loc_sec)
                for (tile_idx, ctr_slice), idx_g, shl_g, loc_g in zip(
                    sparse_tiles, idx_gpus, shl_gpus, loc_gpus
                ):
                    cache[(ao_deriv, tile_idx)] = (idx_g, shl_g, ctr_slice, loc_g)

    if ngrids % blksize != 0:
        tail_coords = grids.coords[n_full * blksize :]
        gridcube = grids.gen_cube(opt._sorted_mol, None, tail_coords)
        cache[(ao_deriv, n_full)] = screen_cube_shells(gridcube, opt, cutoff=cutoff)
    return cache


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
    hermi=1,
    with_lapl=False,
    ao_idx=None,
    buf=None,
    dm_buf=None,
    mo_buf=None,
):
    """Evaluate density with GPU4PySCF ``NumInt``."""
    xctype_u = xctype.upper()
    cpos = getattr(dms, "_cpos", None)
    nao_sub = ao.shape[0] if xctype_u in ("LDA", "HF") else ao[0].shape[0]
    if cpos is not None:
        cneg = getattr(dms, "_cneg", None)
        n_eff = cpos.shape[1] + (0 if cneg is None else cneg.shape[1])
        # _eval_rho2 does 4 skinny GEMMs vs 1 fat eval_rho(hermi=1) GEMM on GGA.
        factor = 4 if xctype_u in ("GGA", "NLC") else 2
        if 0 < n_eff and factor * n_eff < nao_sub:
            rho = None
            if cpos.shape[1] > 0:
                if ao_idx is not None:
                    out_view = (
                        mo_buf[: nao_sub * cpos.shape[1]].reshape(nao_sub, cpos.shape[1])
                        if mo_buf is not None
                        else None
                    )
                    cpos_sub = cp.take(cpos, ao_idx, axis=0, out=out_view)
                else:
                    cpos_sub = cpos
                rho = numint._eval_rho2(ao, cpos_sub, xctype_u, with_lapl, buf=buf)
            if cneg is not None and cneg.shape[1] > 0:
                if ao_idx is not None:
                    out_view = (
                        mo_buf[: nao_sub * cneg.shape[1]].reshape(nao_sub, cneg.shape[1])
                        if mo_buf is not None
                        else None
                    )
                    cneg_sub = cp.take(cneg, ao_idx, axis=0, out=out_view)
                else:
                    cneg_sub = cneg
                rho_neg = numint._eval_rho2(ao, cneg_sub, xctype_u, with_lapl, buf=buf)
                rho = -rho_neg if rho is None else (rho - rho_neg)
            return rho
    mo_coeff = getattr(dms, "mo_coeff", None)
    if cpos is None and mo_coeff is not None:
        if ao_idx is not None:
            mo_coeff = cp.take(mo_coeff, ao_idx, axis=0)
        return ni.eval_rho2(
            mol, ao, mo_coeff, dms.mo_occ, non0tab, xctype, with_lapl
        )
    dm_arr = cp.asarray(dms)
    dm_contig = dm_arr if dm_arr.flags.c_contiguous else cp.ascontiguousarray(dm_arr)
    if ao_idx is not None:
        dm_out = (
            dm_buf[: nao_sub * nao_sub].reshape(nao_sub, nao_sub)
            if dm_buf is not None
            else None
        )
        dm_eval = take_last2d(dm_contig, ao_idx, out=dm_out)
    else:
        dm_eval = dm_contig
    if buf is not None:
        return ni.eval_rho(
            mol, ao, dm_eval, non0tab, xctype, hermi=hermi, with_lapl=with_lapl, buf=buf
        )
    return ni.eval_rho(
        mol, ao, dm_eval, non0tab, xctype, hermi=hermi, with_lapl=with_lapl
    )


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
    rho_buf=None,
    dm_buf=None,
    mo_buf=None,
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
            ni,
            mol,
            ao_value[:4],
            dma,
            xctype="GGA",
            hermi=1,
            with_lapl=False,
            ao_idx=ao_idx,
            buf=rho_buf,
            dm_buf=dm_buf,
            mo_buf=mo_buf,
        )
        rho[1] = rho_evaluator(
            ni,
            mol,
            ao_value[:4],
            dmb,
            xctype="GGA",
            hermi=1,
            with_lapl=False,
            ao_idx=ao_idx,
            buf=rho_buf,
            dm_buf=dm_buf,
            mo_buf=mo_buf,
        )
    else:
        rho = rho_evaluator(
            ni,
            mol,
            ao_value[:4],
            dms,
            xctype="GGA",
            hermi=1,
            with_lapl=False,
            ao_idx=ao_idx,
            buf=rho_buf,
            dm_buf=dm_buf,
            mo_buf=mo_buf,
        )
    if profile is not None:
        profile.mark("density")
    return ao_value, rho, ao_idx


def _eval_xcfuns_compact(
    ni: numint.NumInt,
    rho,
    input_level: int,
    ncube: int,
    *,
    unrestricted: bool,
):
    """Evaluate Libxc component functionals once with shared rho/sigma buffers."""
    spin = 1 if unrestricted else 0
    specs = _CUBE_COMPONENT_SPECS[:input_level]
    xcfuns_list = [ni._init_xcfuns(code, spin, ni.omega) for code, _ in specs]
    if not all(xf.on_gpu for xcfuns in xcfuns_list for xf, _ in xcfuns):
        return None

    if unrestricted:
        rho2 = cp.empty((ncube, 2), dtype=cp.float64)
        rho2[:, 0] = rho[0, 0]
        rho2[:, 1] = rho[1, 0]
        rho0 = rho[0, 0] + rho[1, 0]
        inp_lda = {"rho": rho2}
        if input_level > 2:
            sigma3 = cp.empty((ncube, 3), dtype=cp.float64)
            _get_uks_sigma_kernel()(
                rho[0, 1], rho[0, 2], rho[0, 3],
                rho[1, 1], rho[1, 2], rho[1, 3],
                sigma3,
            )
            inp_gga = {"rho": rho2, "sigma": sigma3}
        else:
            inp_gga = None
        vrho = cp.empty((input_level, 2, ncube), dtype=cp.float64)
        vsigma = cp.empty((max(input_level - 2, 0), 3, ncube), dtype=cp.float64)
    else:
        rho0 = rho[0]
        inp_lda = {"rho": rho0}
        if input_level > 2:
            sigma = cp.empty(ncube, dtype=cp.float64)
            _get_rks_sigma_kernel()(rho[1], rho[2], rho[3], sigma)
            inp_gga = {"rho": rho0, "sigma": sigma}
        else:
            inp_gga = None
        vrho = cp.empty((input_level, ncube), dtype=cp.float64)
        vsigma = cp.empty((max(input_level - 2, 0), ncube), dtype=cp.float64)

    input_mat = cp.empty((input_level, ncube), dtype=cp.float64)
    for k, ((_, fam), xcfuns) in enumerate(zip(specs, xcfuns_list)):
        inp = inp_lda if fam == "LDA" else inp_gga
        if len(xcfuns) == 1:
            xf, w = xcfuns[0]
            res = xf.compute(inp, do_exc=True, do_vxc=True)
            zk = res["zk"].ravel()
            vr = res["vrho"]
            vs = res["vsigma"] if fam == "GGA" else None
            if w != 1.0:
                zk = zk * w
                vr = vr * w
                if vs is not None:
                    vs = vs * w
        else:
            zk = None
            vr = None
            vs = None
            for xf, w in xcfuns:
                res = xf.compute(inp, do_exc=True, do_vxc=True)
                zk_i = res["zk"].ravel() * w
                vr_i = res["vrho"] * w
                zk = zk_i if zk is None else (zk + zk_i)
                vr = vr_i if vr is None else (vr + vr_i)
                if fam == "GGA":
                    vs_i = res["vsigma"] * w
                    vs = vs_i if vs is None else (vs + vs_i)
        input_mat[k] = zk * rho0
        if unrestricted:
            vrho[k] = vr.T
            if fam == "GGA":
                vsigma[k - 2] = vs.T
        else:
            vrho[k] = vr.ravel()
            if fam == "GGA":
                vsigma[k - 2] = vs.ravel()
    return input_mat, vrho, vsigma


def contract_cube_vxc(
    vxc_data,
    middle_cube,
    rho,
    *,
    unrestricted: bool,
    half_density: bool = True,
):
    """Contract model derivatives with compact or full component potentials."""
    if isinstance(vxc_data, tuple) and vxc_data[0] == "compact":
        _, vrho, vsigma = vxc_data
        input_level = vrho.shape[0]
        ncube = rho.shape[-1]
        nspin = 2 if unrestricted else 1
        m = cp.ascontiguousarray(middle_cube.transpose(1, 0, 2)).reshape(
            input_level, ncube
        )
        wv = cp.empty((nspin, 4, ncube), dtype=cp.float64)
        density_scale = 0.5 if half_density else 1.0
        if unrestricted:
            wv[:, 0] = cp.sum(m[:, None, :] * vrho, axis=0) * density_scale
            if input_level > 2:
                vsig = cp.sum(m[2:, None, :] * vsigma, axis=0)
                wv[0, 1:4] = (2.0 * vsig[0])[None, :] * rho[0, 1:4] + vsig[1][None, :] * rho[1, 1:4]
                wv[1, 1:4] = vsig[1][None, :] * rho[0, 1:4] + (2.0 * vsig[2])[None, :] * rho[1, 1:4]
            else:
                wv[:, 1:4] = 0.0
        else:
            wv[0, 0] = cp.sum(m * vrho, axis=0) * density_scale
            if input_level > 2:
                vsig2 = 2.0 * cp.sum(m[2:] * vsigma, axis=0)
                cp.multiply(vsig2[None, :], rho[1:4], out=wv[0, 1:4])
            else:
                wv[0, 1:4] = 0.0
        return wv

    if unrestricted:
        wv = cp.einsum("islpC,piC->slpC", vxc_data, middle_cube, optimize=True)
    else:
        wv = cp.einsum("ixgC,giC->xgC", vxc_data, middle_cube, optimize=True)[None]
    wv = wv.reshape(2 if unrestricted else 1, 4, rho.shape[-1])
    if half_density:
        wv[:, 0] *= 0.5  # The density term is doubled by symmetrization.
    return wv


def eval_cube_xc_components(
    ni: numint.NumInt,
    rho,
    input_level: int,
    number_of_cube: int,
    cube_size: int,
    *,
    unrestricted: bool,
    feature_xc: str = "b3lyp",
    compact_vxc: bool = False,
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
        compact = (
            _eval_xcfuns_compact(
                ni, rho, input_level, ncube, unrestricted=unrestricted
            )
            if hasattr(ni, "_init_xcfuns")
            else None
        )
        if compact is not None:
            input_mat, vrho, vsigma = compact
            if profile is not None:
                profile.record_host_time("input-buffer allocation", allocation_start)
                profile.mark("component XC")
            input_mat = input_mat.reshape(
                (input_level, number_of_cube, cube_size)
            ).transpose(1, 0, 2)
            if compact_vxc:
                if profile is not None:
                    profile.mark("cube reshape")
                return input_mat, ("compact", vrho, vsigma)
            if unrestricted:
                vxc_mat = cp.zeros((input_level, 2, 4, ncube), dtype=cp.float64)
                vxc_mat[:, :, 0] = vrho
                if input_level > 2:
                    vxc_mat[2:, 0, 1:4] = (
                        2.0 * vsigma[:, 0:1, :] * rho[None, 0, 1:4]
                        + vsigma[:, 1:2, :] * rho[None, 1, 1:4]
                    )
                    vxc_mat[2:, 1, 1:4] = (
                        vsigma[:, 1:2, :] * rho[None, 0, 1:4]
                        + 2.0 * vsigma[:, 2:3, :] * rho[None, 1, 1:4]
                    )
                vxc_mat = vxc_mat.reshape(
                    (input_level, 2, 4, number_of_cube, cube_size)
                )
            else:
                vxc_mat = cp.zeros((input_level, 4, ncube), dtype=cp.float64)
                vxc_mat[:, 0] = vrho
                if input_level > 2:
                    vxc_mat[2:, 1:4] = (2.0 * vsigma)[:, None, :] * rho[None, 1:4, :]
                vxc_mat = vxc_mat.reshape(
                    (input_level, 4, number_of_cube, cube_size)
                )
            if profile is not None:
                profile.mark("cube reshape")
            return input_mat, vxc_mat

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
    "_tile_blksize",
    "contract_cube_vxc",
    "eval_cube_ao_and_rho",
    "eval_cube_xc_components",
    "precompute_cube_shell_cache",
    "prepare_density_factors",
]
