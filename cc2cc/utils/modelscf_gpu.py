"""GPU model-SCF hooks for explicitly selected restricted or unrestricted spin."""

# pylint: disable=W0212

import types

import cupy as cp
from gpu4pyscf.dft.numint import _scale_ao
from gpu4pyscf.grad import rhf as rhf_grad
from gpu4pyscf.grad import rks as rks_grad
from gpu4pyscf.grad import uhf as uhf_grad
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import add_sparse, tag_array, take_last2d, transpose_sum

from cc2cc.utils.GridsGPU import (
    _tile_blksize,
    contract_cube_vxc,
    eval_cube_ao_and_rho,
    eval_cube_xc_components,
    eval_xc_eff_gpu,
    get_cached_gdftopt,
    iterate_grid_response_segments,
    iterate_grid_segments,
    precompute_cube_shell_cache,
    prepare_density_factors,
    screen_cube_shells,
)
from cc2cc.utils.ModelClass import ModelClass
from cc2cc.utils.helper.runtime.env_var import MAX_GPU_JK_NAO
from cc2cc.utils.helper.runtime.xc_profile import XCStageProfiler


def get_veff_modified_gpu(
    ks, modeldict: ModelClass, max_memory_gpu=15000, *, unrestricted: bool
) -> None:
    """Install the GPU model potential with an explicitly selected spin mode."""
    nspin = 2 if unrestricted else 1

    def nr_model(ni, mol, grids, xc_code, dms, max_memory):
        profile = XCStageProfiler("UKS" if unrestricted else "RKS")
        xctype = ni._xc_type(xc_code)

        grids.opt = get_cached_gdftopt(grids, mol)
        sorted_mol = grids.opt._sorted_mol
        if unrestricted:
            dma, dmb = dms
            dma = cp.asarray(dma)
            dmb = cp.asarray(dmb)
        dms_sorted = prepare_density_factors(
            dms, grids.opt, unrestricted=unrestricted, mol=mol, hermi=1
        )

        nao = mol.nao
        cache_sig = (
            grids._model_gdftopt_key,
            int(grids.coords.data.ptr),
            int(grids.coords.shape[0]),
            getattr(grids, "cube_type", None),
            getattr(grids, "cube_size", None),
            max_memory,
        )
        if getattr(grids, "_cube_non0ao_sig", None) != cache_sig:
            grids._cube_non0ao_cache = {}
            grids._cube_non0ao_sig = cache_sig
        shell_cache = grids._cube_non0ao_cache

        nelec = cp.zeros((nspin, 1), dtype=cp.float64)
        excsum = cp.zeros(1, dtype=cp.float64)
        vmat = cp.zeros((nspin, 1, nao, nao), dtype=cp.float64)
        profile.mark("setup")

        if xctype == "GGA":
            free_hw, total_hw = cp.cuda.runtime.memGetInfo()
            pool = cp.get_default_memory_pool()
            pool_used = pool.used_bytes()
            pool_free = pool.total_bytes() - pool_used
            pool_limit = pool.get_limit()
            cupy_avail = free_hw + pool_free
            if pool_limit > 0:
                cupy_avail = min(cupy_avail, max(pool_limit - pool_used, 0))
            requested_bytes = int(max_memory * 1e6)
            # Reserve 20% of remaining device/pool headroom for DF-JK and PyTorch temporaries.
            usable_bytes = max(256_000_000, min(requested_bytes, int(cupy_avail * 0.80)))
            max_super_centers = 49152 if total_hw <= 50_000_000_000 else 98304
            per_center_overhead = 96000 * nspin
            ao_arena = cp.empty(
                max(1, int(usable_bytes * 0.68) // 8), dtype=cp.float64
            )
            aow_buffer = None
            rho_buf = None
            dm_buf = None
            mo_buf = None
            pending_tiles = []
            arena_cursor = 0
            super_centers = 0

            def flush_super_batch():
                nonlocal aow_buffer, dm_buf
                if not pending_tiles:
                    return
                if len(pending_tiles) == 1:
                    weights_super = pending_tiles[0][3]
                    rho_super = pending_tiles[0][2]
                else:
                    weights_super = cp.concatenate(
                        [tile[3] for tile in pending_tiles], axis=0
                    )
                    rho_super = cp.concatenate(
                        [tile[2] for tile in pending_tiles], axis=-1
                    )
                rho_cube, vxc_mat = eval_cube_xc_components(
                    ni,
                    rho_super,
                    grids.input_level,
                    super_centers,
                    grids.cube_size,
                    unrestricted=unrestricted,
                    feature_xc=getattr(grids, "feature_xc", "b3lyp"),
                    compact_vxc=True,
                    profile=profile,
                )
                energy_den, middle_cube = eval_xc_eff_gpu(
                    modeldict, rho_cube, weights_super
                )
                profile.mark("model + DLPack")

                excsum[0] += cp.sum(energy_den)
                wv_super = contract_cube_vxc(
                    vxc_mat,
                    middle_cube,
                    rho_super,
                    unrestricted=unrestricted,
                    half_density=True,
                )
                profile.mark("XC contraction")

                pt0 = 0
                for ao_t, ao_idx_t, rho_t, _ in pending_tiles:
                    ncube_t = rho_t.shape[-1]
                    pt1 = pt0 + ncube_t
                    if ao_t.shape[1] > 0:
                        if aow_buffer is None or aow_buffer.size < ao_t[0].size:
                            aow_buffer = cp.empty(ao_t[0].size, dtype=cp.float64)
                        for spin in range(nspin):
                            wv_t = cp.ascontiguousarray(wv_super[spin, :, pt0:pt1])
                            aow = _scale_ao(ao_t, wv_t, out=aow_buffer)
                            profile.mark("AO weighting")
                            if ao_idx_t is None:
                                vmat[spin, 0] += cp.dot(ao_t[0], aow.T)
                            else:
                                nao_t = ao_t.shape[1]
                                need_vtmp = nao_t * nao_t
                                if dm_buf is None or dm_buf.size < need_vtmp:
                                    dm_buf = cp.empty(need_vtmp, dtype=cp.float64)
                                vtmp = dm_buf[:need_vtmp].reshape(nao_t, nao_t)
                                ao_t[0].dot(aow.T, out=vtmp)
                                add_sparse(vmat[spin, 0], vtmp, ao_idx_t)
                            profile.mark("matrix GEMM")
                    pt0 = pt1
                del weights_super, rho_super, rho_cube, vxc_mat, energy_den, middle_cube, wv_super
                pending_tiles.clear()

            tile_memory = max(max_memory // (2 * modeldict.model.cube_size), 1)
            blksize = _tile_blksize(
                grids.coords.shape[0], nao, 1, tile_memory, getattr(grids, "cube_size", 1)
            )
            if not shell_cache:
                shell_cache.update(
                    precompute_cube_shell_cache(grids, grids.opt, blksize, ao_deriv=1)
                )
                profile.mark("AO screening")
            spin_dms = dms_sorted if unrestricted else (dms_sorted,)
            max_mo = max(
                (
                    max(
                        getattr(d, "_cpos").shape[1],
                        0 if getattr(d, "_cneg", None) is None else getattr(d, "_cneg").shape[1],
                    )
                    if getattr(d, "_cpos", None) is not None
                    else 0
                    for d in spin_dms
                ),
                default=0,
            )
            max_n_eff = max(
                (
                    (
                        getattr(d, "_cpos").shape[1]
                        + (0 if getattr(d, "_cneg", None) is None else getattr(d, "_cneg").shape[1])
                    )
                    if getattr(d, "_cpos", None) is not None
                    else 0
                    for d in spin_dms
                ),
                default=0,
            )
            for block_idx, (weights, coords) in enumerate(
                iterate_grid_segments(
                    sorted_mol,
                    grids,
                    nao,
                    1,
                    max_memory=tile_memory,
                )
            ):
                gridcube = grids.gen_cube(sorted_mol, dms_sorted, coords)
                profile.record_block(len(coords), len(gridcube.coords))
                profile.mark("cube coordinates")
                cache_key = (1, block_idx)
                if cache_key in shell_cache:
                    shell_slice = shell_cache[cache_key]
                else:
                    shell_slice = screen_cube_shells(gridcube, grids.opt)
                    shell_cache[cache_key] = shell_slice
                    profile.mark("AO screening")
                nao_block = (
                    sorted_mol.nao if shell_slice is None else int(len(shell_slice[0]))
                )
                ncube_tile = len(gridcube.coords)
                ao_t_size = 4 * nao_block * ncube_tile
                n_centers = len(coords)
                needed_bytes = (arena_cursor + ao_t_size) * 8 + (
                    super_centers + n_centers
                ) * per_center_overhead
                if pending_tiles and (
                    arena_cursor + ao_t_size > ao_arena.size
                    or needed_bytes > usable_bytes
                    or super_centers + n_centers > max_super_centers
                ):
                    flush_super_batch()
                    arena_cursor = 0
                    super_centers = 0
                if ao_t_size > ao_arena.size:
                    ao_arena = cp.empty(ao_t_size, dtype=cp.float64)
                tile_buf = (
                    ao_arena[arena_cursor : arena_cursor + ao_t_size]
                    if ao_t_size > 0
                    else None
                )
                if nao_block > 0 and ncube_tile > 0:
                    need_rho = max(nao_block, 2 * max_n_eff) * ncube_tile
                    if rho_buf is None or rho_buf.size < need_rho:
                        rho_buf = cp.empty(need_rho, dtype=cp.float64)
                    if shell_slice is not None:
                        need_dm = nao_block * nao_block
                        if dm_buf is None or dm_buf.size < need_dm:
                            dm_buf = cp.empty(need_dm, dtype=cp.float64)
                        if max_mo > 0:
                            need_mo = nao_block * max_mo
                            if mo_buf is None or mo_buf.size < need_mo:
                                mo_buf = cp.empty(need_mo, dtype=cp.float64)
                ao_t, rho_t, ao_idx_t = eval_cube_ao_and_rho(
                    sorted_mol,
                    gridcube.coords,
                    ni,
                    dms_sorted,
                    grids.opt,
                    unrestricted=unrestricted,
                    ao_deriv=1,
                    ao_buffer=tile_buf,
                    shell_slice=shell_slice,
                    rho_buf=rho_buf,
                    dm_buf=dm_buf,
                    mo_buf=mo_buf,
                    profile=profile,
                )
                pending_tiles.append((ao_t, ao_idx_t, rho_t, weights))
                arena_cursor += ao_t_size
                super_centers += n_centers
                del gridcube

            flush_super_batch()
            del ao_arena, aow_buffer, rho_buf, dm_buf, mo_buf

            vmat = vmat.reshape((-1, nao, nao))
            if unrestricted:
                vmat = vmat + vmat.transpose(0, 2, 1)
            else:
                vmat = transpose_sum(vmat)
            vmat = vmat.reshape(nspin, 1, nao, nao)
        else:
            mode = "uks" if unrestricted else "rks"
            raise NotImplementedError(f"numint.nr_{mode} for functional {xc_code}")

        if unrestricted:
            if isinstance(dma, cp.ndarray) and dma.ndim == 2:
                vmat = vmat[:, 0]
                nelec = nelec.reshape(2)
                excsum = excsum[0]
            if grids.opt is not None:
                vmat[0] = grids.opt.unsort_orbitals(vmat[0], axis=[0, 1])
                vmat[1] = grids.opt.unsort_orbitals(vmat[1], axis=[0, 1])
                grids.opt = None
        else:
            vmat = vmat[0, 0]
            nelec = nelec[0, 0]
            excsum = excsum[0]
            if grids.opt is not None:
                vmat = grids.opt.unsort_orbitals(vmat, axis=[0, 1])
                grids.opt = None

        profile.mark("symmetry + unsort")
        profile.report(logger, ks)
        return nelec, excsum, vmat

    def get_veff(ks_, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
        logger.info(ks_, "Using modified get_veff (gpu4pyscf)")
        if mol is None:
            mol = ks_.mol
        if dm is None:
            dm = ks_.make_rdm1()

        t0 = (logger.process_clock(), logger.perf_counter())
        ground_state = (
            dm.ndim == 3 and dm.shape[0] == 2
            if unrestricted
            else isinstance(dm, cp.ndarray) and dm.ndim == 2
        )
        ni = ks_._numint
        if hermi == 2:
            n, exc, vxc = ((0, 0) if unrestricted else 0), 0, 0
        else:
            n, exc, vxc = nr_model(
                ni, mol, ks_.grids, ks_.xc, dm, max_memory=max_memory_gpu
            )
            logger.info(ks_, "nelec by numeric integration = %s", n)
            t0 = logger.timer(ks_, "  vxc" if unrestricted else "vxc", *t0)
            if ks_.do_nlc():
                ks_.initialize_grids(mol, dm)
                nlc_code = ks_.xc if ni.libxc.is_nlc(ks_.xc) else ks_.nlc
                _, enlc, vnlc = ni.nr_nlc_vxc(
                    mol, ks_.nlcgrids, nlc_code, dm, max_memory=max_memory_gpu
                )
                exc += enlc
                vxc += vnlc
                logger.info(ks_, "NLC (%s) energy = %.12g Ha", nlc_code, enlc)

        if mol.nao > MAX_GPU_JK_NAO:
            logger.info(
                ks_,
                "Large system detected: %d AO, using CPU for J/K calculations",
                mol.nao,
            )
            if getattr(ks_, "ks_jk", None) is None:
                ks_.ks_jk = ks_.to_cpu()

            def get_j(mol, dm, hermi):
                dm = cp.asnumpy(dm)
                return cp.asarray(ks_.ks_jk.get_j(mol, dm, hermi))

            def get_k(mol, dm, hermi, omega=0):
                dm = cp.asnumpy(dm)
                return cp.asarray(ks_.ks_jk.get_k(mol, dm, hermi, omega=omega))

            def get_jk(mol, dm, hermi):
                dm = cp.asnumpy(dm)
                return cp.asarray(ks_.ks_jk.get_jk(mol, dm, hermi))

        else:
            get_j = ks_.get_j
            get_k = ks_.get_k
            get_jk = ks_.get_jk

        incremental_jk = (
            ks_._eri is None
            and ks_.direct_scf
            and getattr(vhf_last, "vj", None) is not None
        )
        _dm = cp.asarray(dm) - cp.asarray(dm_last) if incremental_jk else dm
        if not ni.libxc.is_hybrid_xc(ks_.xc):
            vk = None
            j_dm = _dm[0] + _dm[1] if unrestricted else _dm
            vj = get_j(mol, j_dm, hermi)
            if incremental_jk:
                vj += vhf_last.vj
            vxc += vj
        else:
            omega, alpha, hyb = ni.rsh_and_hybrid_coeff(ks_.xc, spin=mol.spin)
            if omega == 0:
                vj, vk = get_jk(mol, _dm, hermi)
                vk *= hyb
            elif alpha == 0:
                vj = get_j(mol, _dm, hermi)
                vk = get_k(mol, _dm, hermi, omega=-omega)
                vk *= hyb
            elif hyb == 0:
                vj = get_j(mol, _dm, hermi)
                vk = get_k(mol, _dm, hermi, omega=omega)
                vk *= alpha
            else:
                vj, vk = get_jk(mol, _dm, hermi)
                vk *= hyb
                vklr = get_k(mol, _dm, hermi, omega=omega)
                vklr *= alpha - hyb
                vk += vklr
            if unrestricted:
                vj = vj[0] + vj[1]
            if incremental_jk:
                vj += vhf_last.vj
                vk += vhf_last.vk
            if unrestricted:
                vxc += vj - vk
                if ground_state:
                    exc -= (
                        cp.einsum("ij,ji", dm[0], vk[0]).real
                        + cp.einsum("ij,ji", dm[1], vk[1]).real
                    ) * 0.5
            else:
                vxc += vj - vk * 0.5
                if ground_state:
                    exc -= cp.einsum("ij,ji", dm, vk).real * 0.5 * 0.5

        if ground_state:
            total_dm = dm[0] + dm[1] if unrestricted else dm
            ecoul = cp.einsum("ij,ji", total_dm, vj).real * 0.5
        else:
            ecoul = None
        logger.timer(ks_, "  jk" if unrestricted else "jk", *t0)
        return tag_array(vxc, ecoul=ecoul, exc=exc, vj=vj, vk=vk)

    ks.get_veff = types.MethodType(get_veff, ks)


def get_veff_grad_modified_gpu(
    ks_grad, modeldict: ModelClass, max_memory_gpu=15000, *, unrestricted: bool
) -> None:
    """Install the GPU model gradient with an explicitly selected spin mode."""
    nspin = 2 if unrestricted else 1

    def get_model_gradient(ni, mol, grids, xc_code, dm, grid_response):
        if ni._xc_type(xc_code) != "GGA":
            raise NotImplementedError(f"GPU model gradient for functional {xc_code}")

        opt = get_cached_gdftopt(grids, mol)
        sorted_mol = opt._sorted_mol
        dm_sorted = opt.sort_orbitals(
            cp.asarray(dm), axis=[1, 2] if unrestricted else [0, 1]
        )
        mo_coeff = getattr(dm, "mo_coeff", None)
        mo_occ = getattr(dm, "mo_occ", None)
        if mo_coeff is not None and mo_occ is not None:
            mo_coeff = opt.sort_orbitals(
                cp.asarray(mo_coeff), axis=[1] if unrestricted else [0]
            )
            mo_occ = cp.asarray(mo_occ)
            if unrestricted:
                dms = tuple(
                    tag_array(dm_sorted[spin], mo_coeff=mo_coeff[spin],
                              mo_occ=mo_occ[spin])
                    for spin in range(nspin)
                )
            else:
                dms = tag_array(dm_sorted, mo_coeff=mo_coeff, mo_occ=mo_occ)
        else:
            dms = dm_sorted

        nao = mol.nao
        vmat = cp.zeros((nspin, 3, nao, nao), dtype=cp.float64)
        exc_grid = cp.zeros((mol.natm, 3), dtype=cp.float64)
        memory = max_memory_gpu // (2 * modeldict.model.cube_size)
        if grid_response:
            blocks = iterate_grid_response_segments(
                mol, grids, nao, 2, memory
            )
        else:
            blocks = (
                (None, weights, coords, None)
                for weights, coords in iterate_grid_segments(
                    sorted_mol, grids, nao, 2, memory
                )
            )

        previous_opt = getattr(grids, "opt", None)
        grids.opt = opt
        try:
            for atom, weights, coords, weight1 in blocks:
                gridcube = grids.gen_cube(sorted_mol, dms, coords)
                shell_slice = screen_cube_shells(gridcube, opt)
                cube_rho = (
                    gridcube.gen_cube_rho_uks
                    if unrestricted
                    else gridcube.gen_cube_rho_rks
                )
                rho_cube, vxc_mat, ao = cube_rho(
                    ni, dms, ao_deriv=2, shell_slice=shell_slice
                )
                outputs = eval_xc_eff_gpu(
                    modeldict, rho_cube, weights, weight_response=grid_response
                )
                middle_cube = outputs[1]
                if grid_response:
                    exc_grid += cp.einsum("p,axp->ax", outputs[2], weight1)
                if ao.shape[1] == 0:
                    continue
                if unrestricted:
                    wv = cp.einsum(
                        "islpC,piC->slpC", vxc_mat, middle_cube, optimize=True
                    )
                else:
                    wv = cp.einsum(
                        "ilpC,piC->lpC", vxc_mat, middle_cube, optimize=True
                    )[None]
                wv[:, 0] *= 0.5  # The density term enters both AO-derivative terms.
                wv = wv.reshape(nspin, 4, len(gridcube.coords))
                for spin in range(nspin):
                    vtmp = cp.ascontiguousarray(
                        rks_grad._gga_grad_sum_(
                            ao, cp.ascontiguousarray(wv[spin])
                        )
                    )
                    if gridcube.ao_idx is None:
                        vmat[spin] += vtmp
                        if grid_response:
                            spin_dm_sub = dm_sorted[spin] if unrestricted else dm_sorted
                    else:
                        add_sparse(vmat[spin], vtmp, gridcube.ao_idx)
                        if grid_response:
                            spin_dm_full = dm_sorted[spin] if unrestricted else dm_sorted
                            spin_dm_sub = take_last2d(
                                cp.ascontiguousarray(spin_dm_full), gridcube.ao_idx
                            )
                    if grid_response:
                        # The block's grid points move with their parent nucleus.
                        exc_grid[atom] += 2 * cp.einsum("xij,ji->x", vtmp, spin_dm_sub)
        finally:
            grids.opt = previous_opt

        if not unrestricted:
            vmat = vmat[0]
        return cp.asnumpy(exc_grid) - rhf_grad.contract_h1e_dm(
            sorted_mol, vmat, dm_sorted, hermi=1
        )

    def get_cpu_jk_gradient(ks_grad_, mol, dm, ni):
        import numpy as np
        from pyscf import lib

        from cc2cc.utils.modelscf import _gradient_jk

        mf = ks_grad_.base
        if getattr(mf, "ks_jk", None) is None:
            mf.ks_jk = mf.to_cpu()
        cpu_grad = mf.ks_jk.Gradients()
        auxbasis_response = getattr(ks_grad_, "auxbasis_response", False)
        cpu_grad.auxbasis_response = auxbasis_response
        dm_cpu = cp.asnumpy(cp.asarray(dm))
        mo_coeff = getattr(dm, "mo_coeff", None)
        mo_occ = getattr(dm, "mo_occ", None)
        if mo_coeff is not None and mo_occ is not None:
            dm_cpu = lib.tag_array(
                dm_cpu, mo_coeff=cp.asnumpy(cp.asarray(mo_coeff)),
                mo_occ=cp.asnumpy(cp.asarray(mo_occ)),
            )
        vjk, e1_aux = _gradient_jk(
            cpu_grad, ni, mf.xc, mol, dm_cpu,
            unrestricted=unrestricted, auxbasis_response=auxbasis_response,
        )
        hybrid = ni.libxc.is_hybrid_xc(mf.xc)
        if unrestricted and not hybrid:
            contract_dm = dm_cpu[0] + dm_cpu[1]
        else:
            contract_dm = dm_cpu
        gradient = np.zeros((mol.natm, 3), dtype=np.float64)
        for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            if unrestricted and hybrid:
                gradient[atom] = 2 * np.einsum(
                    "sxij,sji->x", vjk[:, :, p0:p1], contract_dm[:, :, p0:p1]
                )
            else:
                gradient[atom] = 2 * np.einsum(
                    "xij,ji->x", vjk[:, p0:p1], contract_dm[:, p0:p1]
                )
        if e1_aux is not None:
            gradient += e1_aux
        return gradient

    def energy_ee(ks_grad_, mol=None, dm=None, verbose=None):
        if mol is None:
            mol = ks_grad_.mol
        mf = ks_grad_.base
        if dm is None:
            dm = mf.make_rdm1()
        log = logger.new_logger(mol, verbose)
        t0 = log.init_timer()
        with_df = getattr(mf, "with_df", None) is not None
        only_dfj = with_df and bool(getattr(mf, "only_dfj", False))
        if with_df:
            mf.with_df.reset()

        grids = ks_grad_.grids if ks_grad_.grids is not None else mf.grids
        if grids.coords is None:
            grids.build(with_non0tab=False, sort_grids=True)
        ni = mf._numint
        gradient = get_model_gradient(
            ni, mol, grids, mf.xc, dm, ks_grad_.grid_response
        )
        log.timer("model vxc", *t0)

        if mf.do_nlc():
            nlc_dm = dm
            if not ks_grad_.grid_response and (
                getattr(dm, "mo_coeff", None) is None
                or getattr(dm, "mo_occ", None) is None
            ):
                # Fixed-grid VV10 needs orbitals for the supplied density matrix.
                nlc_dm = cp.asarray(dm, dtype=cp.float64)
                mo_occ, mo_coeff = cp.linalg.eigh(nlc_dm)
                nlc_dm = tag_array(nlc_dm, mo_coeff=mo_coeff, mo_occ=mo_occ)
            nlc_orbital, nlc_grid = rks_grad._get_denlc(ks_grad_, mol, nlc_dm)
            gradient += 2 * nlc_orbital
            if ks_grad_.grid_response:
                gradient += nlc_grid

        if mol.nao > MAX_GPU_JK_NAO:
            logger.info(ks_grad_, "Large system detected: using CPU J/K gradients")
            return gradient + get_cpu_jk_gradient(ks_grad_, mol, dm, ni)

        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
        hybrid = ni.libxc.is_hybrid_xc(mf.xc)
        if only_dfj:
            # gpu4pyscf.df.grad ignores mf.only_dfj when k_factor != 0; split DF-J and 4c-K.
            gradient += ks_grad_.jk_energy_per_atom(
                dm, j_factor=1, k_factor=0, hermi=1, verbose=log
            )
            if hybrid:
                direct_jk_energy = (
                    uhf_grad.Gradients.jk_energy_per_atom
                    if unrestricted
                    else rhf_grad.Gradients.jk_energy_per_atom
                )
                k_factor = hyb if omega == 0 else alpha
                if k_factor != 0:
                    gradient += direct_jk_energy(
                        ks_grad_,
                        dm,
                        j_factor=0,
                        k_factor=k_factor,
                        hermi=1,
                        verbose=log,
                    )
                if omega != 0 and hyb != alpha:
                    gradient += direct_jk_energy(
                        ks_grad_,
                        dm,
                        j_factor=0,
                        k_factor=hyb - alpha,
                        hermi=1,
                        omega=-omega,
                        verbose=log,
                    )
            return gradient
        if with_df or omega == 0:
            k_factor = hyb
        else:
            k_factor = alpha if hybrid else 0
        gradient += ks_grad_.jk_energy_per_atom(
            dm, j_factor=1, k_factor=k_factor, hermi=1, verbose=log
        )
        if hybrid and omega != 0:
            if with_df:
                correction, correction_omega = alpha - hyb, omega
            else:
                # The direct GPU backend evaluates the short-range correction.
                correction, correction_omega = hyb - alpha, -omega
            gradient += ks_grad_.jk_energy_per_atom(
                dm, j_factor=0, k_factor=correction, hermi=1,
                omega=correction_omega, verbose=log,
            )
        return gradient

    ks_grad.energy_ee = types.MethodType(energy_ee, ks_grad)
    ks_grad.get_veff = types.MethodType(rhf_grad.Gradients.get_veff, ks_grad)


__all__ = [
    "get_veff_modified_gpu",
    "get_veff_grad_modified_gpu",
]
