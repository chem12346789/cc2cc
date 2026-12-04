"""Shared restricted and unrestricted Hartree-Fock grid energies."""

import numpy as np
import pyscf.dft
import pyscf.grad
import pyscf.scf


def hf_reference(mol, grids, name, args, *, evaluate, unrestricted):
    """Generate HF reference data and return the SCF object."""
    hf_class = pyscf.scf.UHF if unrestricted else pyscf.scf.RHF
    print(f"Generate data for {name}, spin {mol.spin}")

    mf = hf_class(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 2500
    mf.verbose = 4
    mf.kernel()
    for level_shift in range(5):
        if args.check_convergence and not mf.converged:
            mf.level_shift = 4 ** (level_shift)
            mf.kernel()
    dm1_hf = mf.make_rdm1(ao_repr=True)
    data = {"e_hf": mf.e_tot, "dm1_hf": dm1_hf}
    if not evaluate:
        data.update(get_hf_energy(mol, grids, mf, dm1_hf, unrestricted=unrestricted))
        hf_grad = pyscf.grad.uhf.Gradients if unrestricted else pyscf.grad.rhf.Gradients
        data["grad_hf"] = hf_grad(mf).kernel()
    return data, mf


def get_hf_energy(mol, grids, mf, dm1_hf, evaluate=False, *, unrestricted):
    """Calculate HF energy-density components on the supplied grid."""
    if evaluate and not unrestricted:
        return {}

    import gc
    from time import strftime

    import torch

    from cc2cc.utils.helper.chemistry.grid_energy import (
        ecp_energy_density,
        nuclear_energy_density,
        orbital_gradient_squared,
        block_loop_rdm2,
    )
    from cc2cc.utils.helper.chemistry.tensor_helper import parallel_einsum

    print(
        "Using NumPy arrays for get_hf_energy; "
        "contractions use the selected device.\n"
    )
    ao_value = pyscf.dft.numint.eval_ao(mol, grids.coords, deriv=2)
    ao_2_diag = ao_value[4] + ao_value[7] + ao_value[9]
    ao_value = ao_value[:4]
    ao_1 = ao_value[1:4]

    if unrestricted:
        rho_alpha = pyscf.dft.numint.eval_rho(mol, ao_value, dm1_hf[0], xctype="GGA")
        rho_beta = pyscf.dft.numint.eval_rho(mol, ao_value, dm1_hf[1], xctype="GGA")
        if evaluate:
            return {}
        dm_total = dm1_hf[0] + dm1_hf[1]
        rho_total = rho_alpha[0] + rho_beta[0]
    else:
        dm_total = dm1_hf
        rho_total = pyscf.dft.numint.eval_rho(mol, ao_value, dm1_hf, xctype="GGA")[0]
    ecp_hf_grids = ecp_energy_density(mol, ao_value[0], dm_total)

    print("Start K part from HF...")
    exc_k_hf_grids = np.zeros_like(grids.weights)
    grid_batch_size = min(65536, max(1, (12 * 1024**3) // (8 * mol.nao**2)))
    progress = -1
    for start in range(0, len(grids.coords), grid_batch_size):
        stop = min(start + grid_batch_size, len(grids.coords))
        percent = start * 100 // len(grids.coords)
        if percent // 10 > progress:
            print(f"Progress: {percent:.1f}%", flush=True)
            progress = percent // 10
        ao_batch = ao_value[0][start:stop]
        print(
            f"[HF exchange] grids {start}:{stop} integrals started "
            f"at {strftime('%Y-%m-%d %H:%M:%S')}",
            flush=True,
        )
        rinv = mol.intor("int1e_grids", grids=grids.coords[start:stop])
        for block, (i_slice, j_slice, k_slice, l_slice) in enumerate(
            block_loop_rdm2(mol.nao), start=1
        ):
            # Exchange is spin-diagonal; RHF uses the spin-summed density.
            if unrestricted:
                print(
                    f"[HF exchange] block {block} spin density started "
                    f"at {strftime('%Y-%m-%d %H:%M:%S')}",
                    flush=True,
                )
                dm12_hf = parallel_einsum(
                    "pr,qs->pqrs",
                    dm1_hf[0][i_slice, k_slice],
                    dm1_hf[0][j_slice, l_slice],
                ) + parallel_einsum(
                    "pr,qs->pqrs",
                    dm1_hf[1][i_slice, k_slice],
                    dm1_hf[1][j_slice, l_slice],
                )
            else:
                dm12_hf = None
            print(
                f"[HF exchange] block {block} contraction started "
                f"at {strftime('%Y-%m-%d %H:%M:%S')}",
                flush=True,
            )
            if unrestricted:
                exc_k_hf_grids[start:stop] += -0.5 * parallel_einsum(
                    "ijkl,pi,pj,pkl->p",
                    dm12_hf,
                    ao_batch[:, i_slice],
                    ao_batch[:, j_slice],
                    rinv[:, k_slice, l_slice],
                )
            else:
                exc_k_hf_grids[start:stop] += -0.25 * parallel_einsum(
                    "ik,jl,pi,pj,pkl->p",
                    dm1_hf[i_slice, k_slice],
                    dm1_hf[j_slice, l_slice],
                    ao_batch[:, i_slice],
                    ao_batch[:, j_slice],
                    rinv[:, k_slice, l_slice],
                )
            print(
                f"[HF exchange] block {block} cleanup started "
                f"at {strftime('%Y-%m-%d %H:%M:%S')}",
                flush=True,
            )
            del dm12_hf
            gc.collect()
            torch.cuda.empty_cache()
        del rinv
        print(
            f"[HF exchange] grids {start}:{stop} completed "
            f"at {strftime('%Y-%m-%d %H:%M:%S')}",
            flush=True,
        )
    print(
        f"Exchange part done. at {strftime('%Y-%m-%d %H:%M:%S')}\n",
        flush=True,
    )

    print("Start hatree part from HF...")
    int1e_grids = mol.intor("int1e_grids", grids=grids.coords)
    hatree_hf_grids = np.zeros_like(grids.weights)
    vele = parallel_einsum("pij,ij->p", int1e_grids, dm_total)
    hatree_hf_grids += 0.5 * vele * rho_total
    print("Hatree part done.\n")

    print("Start kinetic part from HF...")
    kin_hf_grids = np.zeros_like(grids.weights)
    kinl_hf_grids = np.zeros_like(grids.weights)
    factor = 0.5 if unrestricted else 1.0
    for i_spin in range(2 if unrestricted else 1):
        coeff = mf.mo_coeff[i_spin] if unrestricted else mf.mo_coeff
        for i in range(mol.nelec[i_spin]):
            part = parallel_einsum(
                "pm,m,n,pn->p",
                ao_value[0],
                coeff[:, i],
                coeff[:, i],
                ao_2_diag,
            )
            kin_hf_grids -= factor * part
            kinl_hf_grids += factor * orbital_gradient_squared(ao_1, coeff[:, i])
    print("Kinetic part done.\n")

    print("Start nuclear part from HF...")
    nuc_hf_grids = nuclear_energy_density(mol, grids, rho_total)
    print("Nuclear part done.\n")

    torch.cuda.empty_cache()
    return {
        "exc_k_hf_grids": exc_k_hf_grids,
        "hatree_hf_grids": hatree_hf_grids,
        "kin_hf_grids": kin_hf_grids,
        "kinl_hf_grids": kinl_hf_grids,
        "nuc_hf_grids": nuc_hf_grids,
        "ecp_hf_grids": ecp_hf_grids,
    }
