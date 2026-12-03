"""Shared VV10 data generation and finite-difference references."""

from __future__ import annotations

import numpy as np

import pyscf
import pyscf.dft
from pyscf.grad import rks as rks_grad

from cc2cc.utils.Grids import Grid
from cc2cc.utils.helper.units import AU2KCALMOL
from cc2cc.utils.helper.chemistry.density_metrics import diff_rho
from cc2cc.utils.reference.reference_b3lyp import (
    b3lyp_finite_difference_gradient,
    converged_b3lyp,
    finite_difference_gradient,
    get_dft_energy,
    get_dft_grad,
    get_dft_input,
)
from cc2cc.utils.helper.chemistry.tensor_helper import parallel_einsum


def eval_nlc_exc_density(
    mol: pyscf.M,
    grids: pyscf.dft.gen_grid.Grids,
    dm: np.ndarray,
    xc_code: str = "vv10",
    max_memory: float = 2000,
) -> np.ndarray:
    """Evaluate NLC energy density at each grid point (energy/volume)."""
    ni = pyscf.dft.numint.NumInt()
    make_rho, nset, nao = ni._gen_rho_evaluator(mol, dm, 1, False, grids)
    assert nset == 1

    rho_blocks = []
    for ao, mask, _, _ in ni.block_loop(
        mol, grids, nao, deriv=1, max_memory=max_memory
    ):
        rho_blocks.append(make_rho(0, ao, mask, "GGA"))
    rho = np.hstack(rho_blocks)

    exc = np.zeros_like(rho[0])
    for nlc_pars, fac in ni.nlc_coeff(xc_code):
        exc_block, _ = pyscf.dft.numint._vv10nlc(
            rho, grids.coords, rho, grids.weights, grids.coords, nlc_pars
        )
        exc += exc_block * fac
    return rho[0] * exc


def _gga_potential_grid_response(mf):
    """Grid-motion part of the GGA Fock derivative omitted by make_h1."""
    mol = mf.mol
    ni = mf._numint
    dm = mf.make_rdm1()
    dms = dm[None] if dm.ndim == 2 else dm
    nao = mol.nao_nr()
    response = np.zeros((len(dms), mol.natm, 3, nao, nao), dtype=np.float64)
    second_derivatives = ((4, 5, 6), (5, 7, 8), (6, 8, 9))
    factors = np.array([0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    for owner, (coords, weights, weight1) in enumerate(
        rks_grad.grids_response_cc(mf.grids)
    ):
        for start in range(0, len(weights), pyscf.dft.numint.BLKSIZE * 8):
            stop = start + pyscf.dft.numint.BLKSIZE * 8
            ao = ni.eval_ao(mol, coords[start:stop], deriv=2)
            dao = np.stack(
                [ao[[axis + 1, *second_derivatives[axis]]] for axis in range(3)]
            )
            rho = np.array(
                [
                    ni.eval_rho(mol, ao[:4], density, xctype="GGA", hermi=1)
                    for density in dms
                ]
            )
            xc_rho = rho[0] if dm.ndim == 2 else rho
            _, vxc, fxc, _ = ni.eval_xc_eff(mf.xc, xc_rho, deriv=2, xctype="GGA")
            if dm.ndim == 2:
                vxc = vxc[None]
                fxc = fxc[None, :, None, :, :]
            drho = []
            for density in dms:
                ao_dm = parallel_einsum("cgi,ij->cgj", ao[:4], density)
                derivative = 2 * parallel_einsum("xcgi,gi->xcg", dao, ao_dm[0])
                derivative[:, 1:] += 2 * parallel_einsum(
                    "cgi,xgi->xcg", ao[1:4], ao_dm[1:4]
                )
                drho.append(derivative)
            dvxc = parallel_einsum("scudg,uxdg->sxcg", fxc, np.array(drho))
            weight = weights[start:stop]
            for spin in range(len(dms)):
                weighted_vxc = vxc[spin] * factors[:, None]
                aow = parallel_einsum("cg,cgi->gi", weighted_vxc, ao[:4])
                response[spin] += parallel_einsum(
                    "axg,gi,gj->axij", weight1[:, :, start:stop], ao[0], aow
                )
                daow = parallel_einsum(
                    "xcg,cgi->xgi", dvxc[spin] * factors[None, :, None], ao[:4]
                )
                daow += parallel_einsum("cg,xcgi->xgi", weighted_vxc, dao)
                response[spin, owner] += parallel_einsum(
                    "xgi,gj->xij", dao[:, 0], aow * weight[:, None]
                )
                response[spin, owner] += parallel_einsum(
                    "gi,xgj->xij", ao[0], daow * weight[None, :, None]
                )
    response += response.swapaxes(-1, -2).copy()
    return response[0] if dm.ndim == 2 else response


def post_dft_vv10_gradient(mf, nlcgrids):
    """Analytical B3LYP+VV10 nuclear gradient, in Hartree/Bohr.

    ``mf`` must contain converged B3LYP RKS/UKS orbitals with NLC disabled.
    Both the B3LYP orbital response and moving integration grids are included.
    """
    if mf.do_nlc() or mf.xc.lower() != "b3lyp":
        raise ValueError("Post-DFT VV10 gradient requires B3LYP without NLC.")
    mol = mf.mol
    dm = mf.make_rdm1()
    dm_tot = dm if dm.ndim == 2 else dm.sum(axis=0)
    grad = mf.nuc_grad_method()
    grad.grid_response = True
    gradient = grad.kernel()
    grid_force, vnlc_deriv = rks_grad.get_nlc_vxc_full_response(
        mf._numint, mol, nlcgrids, "vv10", dm_tot, max_memory=mf.max_memory
    )
    gradient += grid_force
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        gradient[atom] += 2 * parallel_einsum(
            "xij,ij->x",
            vnlc_deriv[:, p0:p1],
            dm_tot[p0:p1],
        )

    hessian = mf.Hessian()
    h1 = hessian.make_h1(mf.mo_coeff, mf.mo_occ)
    grid_h1 = _gga_potential_grid_response(mf)
    if dm.ndim == 2:
        h1 = [h1[atom] + grid_h1[atom] for atom in range(mol.natm)]
    else:
        h1 = tuple(
            [h1[spin][atom] + grid_h1[spin, atom] for atom in range(mol.natm)]
            for spin in range(2)
        )
    mo1, _ = hessian.solve_mo1(mf.mo_energy, mf.mo_coeff, mf.mo_occ, h1)
    _, _, vnlc = mf._numint.nr_nlc_vxc(mol, nlcgrids, "vv10", dm_tot)
    coeffs = (mf.mo_coeff,) if dm.ndim == 2 else mf.mo_coeff
    occupations = (mf.mo_occ,) if dm.ndim == 2 else mf.mo_occ
    responses = (mo1,) if dm.ndim == 2 else mo1
    for coeff, occ, response in zip(coeffs, occupations, responses):
        occupied = coeff[:, occ > 0] * occ[occ > 0]
        for atom in range(mol.natm):
            # mo1 includes the occupied-space overlap (Pulay) response.
            gradient[atom] += 2 * parallel_einsum(
                "ij,xjk,ik->x", vnlc, response[atom], occupied
            )
    return gradient


def post_vv10_fixed_density_gradient(mol, nlcgrids, dm):
    """Explicit post-DFT VV10 gradient at a supplied density, in Hartree/Bohr."""
    dm_tot = dm if dm.ndim == 2 else dm.sum(axis=0)
    grid_force, vnlc_deriv = rks_grad.get_nlc_vxc_full_response(
        pyscf.dft.numint.NumInt(), mol, nlcgrids, "vv10", dm_tot
    )
    gradient = grid_force
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        gradient[atom] += 2 * parallel_einsum(
            "xij,ij->x",
            vnlc_deriv[:, p0:p1],
            dm_tot[p0:p1],
        )
    return gradient


def get_scf_dft_vv10_data(mol, grids, data, args, *, unrestricted, evaluate):
    """Compute SCF-VV10 data starting from the cached B3LYP density."""
    return get_vv10_data(
        mol,
        grids,
        data["dm1_dft"],
        data["e_dft"],
        data.get("dm1_cc"),
        args,
        evaluate=evaluate,
        unrestricted=unrestricted,
    )


def get_post_dft_vv10_data(mol, grids, data, args, *, unrestricted, evaluate):
    """Generate post-DFT VV10 labels for the cached B3LYP reference."""
    mf_dft = None
    if not evaluate and mol.natm > 1:
        dft_class = pyscf.dft.UKS if unrestricted else pyscf.dft.RKS
        mf_dft = dft_class(mol, xc="b3lyp")
        mf_dft.conv_tol = 1e-12
        mf_dft.conv_tol_grad = 1e-08
        mf_dft.max_cycle = 200
        mf_dft.verbose = 4
        # Match the grid pruning used for the original B3LYP reference.
        mf_dft.initialize_grids(mol, data["dm1_hf"])
        mf_dft.kernel(dm0=data["dm1_dft"])
        if args.check_convergence and not mf_dft.converged:
            raise RuntimeError("Post-DFT VV10 B3LYP reference did not converge.")
        if not (
            np.allclose(mf_dft.make_rdm1(), data["dm1_dft"], rtol=0, atol=1e-6)
            and np.isclose(mf_dft.e_tot, data["e_dft"], rtol=0, atol=1e-9)
        ):
            raise RuntimeError(
                "Post-DFT VV10 B3LYP reference differs from the saved density or energy."
            )
    return get_post_vv10_data(
        mol,
        grids,
        data["dm1_dft"],
        data["e_dft"],
        data.get("dm1_cc"),
        args,
        evaluate=evaluate,
        unrestricted=unrestricted,
        mf_dft=mf_dft,
        compute_gradient=not evaluate,
    )


def get_vv10_data(
    mol,
    grids,
    dm_dft,
    e_dft,
    dm_cc,
    args,
    suffix="",
    *,
    unrestricted=False,
    evaluate=False,
):
    """Compute VV10 data using the calculation policy selected by suffix.

    Energies are in Hartree and nuclear gradients in Hartree/Bohr.
    The "_zmp" suffix evaluates the explicit VV10 gradient at the supplied
    density and skips SCF-VV10, finite-difference checks, and density comparisons.
    The caller combines that gradient with the ZMP baseline gradient.
    Other suffixes use self-consistent B3LYP+VV10, including grid labels from
    its converged density. Evaluation skips energy-density and gradient labels.
    """
    if suffix == "_zmp":
        data = get_post_vv10_data(
            mol,
            grids,
            dm_dft,
            e_dft,
            dm_cc,
            args,
            evaluate=True,
            fixed_density=True,
            unrestricted=unrestricted,
        )
        energy_key = "e_post_vv10"
        label = "Post-DFT VV10"
    else:
        data = get_scf_vv10_data(
            mol,
            grids,
            dm_dft,
            dm_cc,
            args,
            evaluate,
            unrestricted=unrestricted,
        )
        energy_key = "e_scf_vv10"
        label = "Self-consistent SCF-VV10"
    print("Energy relative to B3LYP total (kcal/mol):")
    print("  B3LYP baseline:                      0.0")
    print(f"  {label}: " f"{(data[energy_key] - e_dft) * AU2KCALMOL:>16.8f}")
    if suffix:
        data = {f"{key}{suffix}": value for key, value in data.items()}
    return data


def get_post_vv10_data(
    mol,
    grids,
    dm_dft,
    e_dft,
    dm_cc,
    args,
    evaluate=False,
    check_post_vv10_gradient=False,
    fixed_density=False,
    *,
    unrestricted=None,
    mf_dft=None,
    compute_gradient=True,
):
    """Compute post-DFT VV10 on the supplied RKS or UKS density.

    An unconverged B3LYP reference requires ``args.check_convergence=False``.
    """
    if unrestricted is None:
        unrestricted = np.ndim(dm_dft) == 3
    dm_tot = dm_dft[0] + dm_dft[1] if unrestricted else dm_dft
    exc_post_vv10_grid = eval_nlc_exc_density(mol, grids, dm_tot, "vv10")
    enlc = np.dot(exc_post_vv10_grid, grids.weights)
    _, enlc_check, _ = pyscf.dft.numint.NumInt().nr_nlc_vxc(mol, grids, "vv10", dm_tot)
    print(
        "NLC energy check (kcal/mol): difference = "
        f"{(enlc - enlc_check) * AU2KCALMOL:.12e}"
    )
    if not np.isclose(enlc, enlc_check, rtol=1e-10, atol=1e-12):
        raise RuntimeError(
            "NLC grid integral disagrees with nr_nlc_vxc: "
            f"{enlc} vs {enlc_check} Hartree"
        )
    data = {
        "exc_post_vv10_grid": exc_post_vv10_grid,
        "e_post_vv10": e_dft + enlc,
    }
    if compute_gradient and mol.natm == 1:
        data["grad_post_vv10"] = np.zeros((mol.natm, 3), dtype=np.float64)
    elif compute_gradient and fixed_density:
        data["grad_post_vv10"] = post_vv10_fixed_density_gradient(mol, grids, dm_dft)
    elif compute_gradient:
        if mf_dft is None:
            mf_dft = converged_b3lyp(mol, dm0=dm_dft, unrestricted=unrestricted)
        if args.check_convergence and not mf_dft.converged:
            raise RuntimeError("Post-DFT VV10 B3LYP reference did not converge.")
        data["grad_post_vv10"] = post_dft_vv10_gradient(mf_dft, grids)
        if not evaluate and check_post_vv10_gradient:
            # Seed displaced SCFs from the same spin-broken solution.
            dm_reference = mf_dft.make_rdm1()
            data["grad_post_vv10_fd"] = post_vv10_finite_difference_gradient(
                mol, args.grid_level, unrestricted=unrestricted, dm0=dm_reference
            )
            grad_error = np.max(
                np.abs(data["grad_post_vv10"] - data["grad_post_vv10_fd"])
            )
            print(
                "Post-DFT VV10 analytical/FD gradient max difference "
                f"(Hartree/Bohr): {grad_error:.12e}"
            )
            grad_dft = mf_dft.nuc_grad_method()
            grad_dft.grid_response = True
            grad_dft_error = np.max(
                np.abs(
                    grad_dft.kernel()
                    - b3lyp_finite_difference_gradient(
                        mol, unrestricted=unrestricted, dm0=dm_reference
                    )
                )
            )
            print(
                "DFT (B3LYP) analytical/FD gradient max difference "
                f"(Hartree/Bohr): {grad_dft_error:.12e}"
            )
    if not evaluate and dm_cc is not None:
        print(
            "Integrated absolute density difference "
            "(B3LYP/post-DFT VV10 vs CCSD, electrons): "
            f"{diff_rho(mol, dm_dft, dm_cc, grids):.10e}"
        )
    return data


def get_scf_vv10_data(
    mol,
    grids,
    dm_dft,
    dm_cc,
    args,
    evaluate=False,
    *,
    unrestricted=False,
):
    """Compute SCF-VV10 and grid labels from the same converged density."""
    dft_class = pyscf.dft.UKS if unrestricted else pyscf.dft.RKS
    # Exact J/K and shared XC/NLC grids match the energy-density labels.
    mf_scf = dft_class(mol, xc="b3lyp")
    mf_scf.grids = grids
    mf_scf.nlcgrids = grids
    mf_scf.nlc = "vv10"
    mf_scf.conv_tol = 1e-12
    mf_scf.conv_tol_grad = 1e-6
    mf_scf.max_cycle = 200
    mf_scf.verbose = 4
    mf_scf.kernel(dm0=dm_dft)
    if not mf_scf.converged:
        mf_scf.level_shift = 1
        mf_scf.kernel(dm0=dm_dft)
        if not mf_scf.converged:
            raise RuntimeError("SCF-VV10 did not converge.")
    dm_scf_vv10 = mf_scf.make_rdm1()
    data = {
        "e_scf_vv10": float(mf_scf.e_tot),
        "dm1_scf_vv10": dm_scf_vv10,
    }
    dm_tot = dm_scf_vv10.sum(axis=0) if unrestricted else dm_scf_vv10
    exc_scf_vv10_grid = eval_nlc_exc_density(mol, grids, dm_tot, "vv10")
    enlc = np.dot(exc_scf_vv10_grid, grids.weights)
    _, enlc_check, _ = mf_scf._numint.nr_nlc_vxc(mol, grids, "vv10", dm_tot)
    if not np.isclose(enlc, enlc_check, rtol=1e-10, atol=1e-12):
        raise RuntimeError(
            "SCF-VV10 grid integral disagrees with nr_nlc_vxc: "
            f"{enlc} vs {enlc_check} Hartree"
        )
    data["exc_scf_vv10_grid"] = exc_scf_vv10_grid
    if evaluate:
        mapping = get_dft_input(
            mol, grids, dm_scf_vv10, unrestricted=unrestricted, ni=mf_scf._numint
        )
    else:
        energy = get_dft_energy(
            mol,
            grids,
            mf_scf.mo_coeff,
            dm_scf_vv10,
            unrestricted=unrestricted,
        )
        energy["tol_dft_grids"] += exc_scf_vv10_grid
        data.update(
            {key.replace("dft", "scf_vv10"): value for key, value in energy.items()}
        )
        mapping = get_dft_grad(mol, grids, dm_scf_vv10, unrestricted=unrestricted)
    data.update(
        {
            key.replace("dft", "scf_vv10") if "dft" in key else f"{key}_scf_vv10": value
            for key, value in mapping.items()
        }
    )
    if not evaluate:
        if mol.natm == 1:
            data["grad_scf_vv10"] = np.zeros((mol.natm, 3))
        else:
            grad_scf = mf_scf.nuc_grad_method()
            grad_scf.grid_response = True
            data["grad_scf_vv10"] = grad_scf.kernel()
        print(
            "Integrated absolute density difference "
            "(B3LYP vs SCF-VV10, electrons): "
            f"{diff_rho(mol, dm_dft, dm_scf_vv10, grids):.10e}"
        )
        if dm_cc is not None:
            print(
                "Integrated absolute density difference "
                "(SCF-VV10 vs CCSD, electrons): "
                f"{diff_rho(mol, dm_scf_vv10, dm_cc, grids):.10e}"
            )
    return data


def post_vv10_total_energy(mol, grid_level, *, unrestricted=None, dm0=None):
    mf = converged_b3lyp(mol, dm0=dm0, unrestricted=unrestricted)
    dm = mf.make_rdm1()
    dm_tot = dm[0] + dm[1] if np.ndim(dm) == 3 else dm
    grids = Grid(mol, grid_level, 7)
    enlc = np.dot(
        eval_nlc_exc_density(mol, grids, dm_tot, "vv10"),
        np.asarray(grids.weights),
    )
    return float(mf.e_tot) + enlc


def post_vv10_finite_difference_gradient(
    mol,
    grid_level,
    step=1e-3,
    *,
    unrestricted=None,
    dm0=None,
):
    """Central-difference reference gradient in Hartree/Bohr; step in Bohr."""
    energy_kwargs = {} if unrestricted is None else {"unrestricted": unrestricted}
    if dm0 is not None:
        energy_kwargs["dm0"] = dm0
    return finite_difference_gradient(
        mol,
        lambda displaced: post_vv10_total_energy(
            displaced, grid_level, **energy_kwargs
        ),
        step,
    )
