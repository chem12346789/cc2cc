"""VV10 energy-density inputs and their fixed-density directional derivatives."""

from hashlib import sha256
import os
from pathlib import Path
import tempfile

import numpy as np
import pyscf
from pyscf.dft import numint
from pyscf.gto.mole import PTR_EXPCUTOFF


def load_vv10_input_data(
    cache_path,
    mol,
    coords,
    weights,
    dm,
    *,
    unrestricted,
    weight_response=None,
    grid_owners=None,
    projection_dms=(),
    require_cache=False,
):
    """Persist density and requested Jacobians together in an atomic NPY sidecar."""
    projection_dms = tuple(projection_dms)
    force_size = 3 * mol.natm if weight_response is not None else 0
    sizes = [len(value) for value in projection_dms]
    shape = (len(weights), 1 + force_size + sum(sizes))
    digest = sha256(f"vv10-input-v2:{pyscf.__version__}:{unrestricted}:{mol.cart}".encode())
    digest.update(repr(numint.NumInt().nlc_coeff("vv10")).encode())
    # PySCF's raw basis offsets depend on element insertion order, not AO order.
    basis_data = []
    for shell in range(mol.nbas):
        basis_data.extend((
            (mol.bas_atom(shell), mol.bas_angular(shell), mol.bas_kappa(shell)),
            mol.bas_exp(shell),
            mol._libcint_ctr_coeff(shell),
        ))
    for value in (
        mol.atom_coords(), mol._env[PTR_EXPCUTOFF],
        coords, weights, dm, weight_response, grid_owners, *projection_dms,
        *basis_data,
    ):
        if value is None:
            digest.update(b"None")
        else:
            array = np.ascontiguousarray(value)
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(array.tobytes())
    cache_path = Path(cache_path)
    path = cache_path.with_name(f"{cache_path.stem}_{digest.hexdigest()}.npy")
    if path.exists():
        saved = np.load(path, mmap_mode="c", allow_pickle=False)
        if saved.shape != shape or saved.dtype != np.float64:
            raise ValueError(f"{path}: invalid VV10 input/derivative cache.")
    elif require_cache:
        raise FileNotFoundError(f"{path}: missing VV10 input/derivative cache.")
    else:
        print(f"{cache_path.stem}: evaluating VV10 input and requested derivatives.")
        density, forces, projections = vv10_input_data(
            mol, coords, weights, dm, unrestricted=unrestricted,
            weight_response=weight_response, grid_owners=grid_owners,
            projection_dms=projection_dms,
        )
        saved = np.empty(shape, dtype=np.float64)
        saved[:, 0] = density
        if force_size:
            saved[:, 1:1 + force_size] = forces
        offset = 1 + force_size
        for size, response in zip(sizes, projections):
            saved[:, offset:offset + size] = response
            offset += size
        if not np.isfinite(saved).all():
            raise ValueError(f"{path}: non-finite VV10 input or derivatives.")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, suffix=".npy", delete=False
            ) as handle:
                temporary_path = handle.name
                np.save(handle, saved, allow_pickle=False)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.unlink(temporary_path)
        print(f"Saved VV10 input and requested derivatives to {path}.")
    forces = saved[:, 1:1 + force_size] if force_size else None
    projections = []
    offset = 1 + force_size
    for size in sizes:
        projections.append(saved[:, offset:offset + size])
        offset += size
    return saved[:, 0], forces, projections


def _vv10_density_jvp(rho, coords, weights, drho, dcoords, dweights, pars):
    """Differentiate the unweighted VV10 energy density on a common grid."""
    active = rho[0] >= 1e-8
    result = np.zeros((rho.shape[1], drho.shape[2]), dtype=np.float64)
    if not np.any(active):
        return result

    r = rho[0, active]
    grad = rho[1:, active]
    xyz = coords[active]
    w = weights[active]
    dr = drho[0, active]
    dgrad = drho[1:, active]
    dxyz = dcoords[active]
    dw = dweights[active]

    b, c = pars
    pi43 = 4 * np.pi / 3
    beta = (3 / b**2) ** 0.75 / 32
    gradient_squared = np.sum(grad**2, axis=0)
    dgradient_squared = 2 * np.einsum("ap,apd->pd", grad, dgrad)
    omega = np.sqrt(c * gradient_squared**2 / r**4 + pi43 * r)
    domega = (
        c
        * (
            2 * gradient_squared[:, None] * dgradient_squared / r[:, None] ** 4
            - 4 * gradient_squared[:, None] ** 2 * dr / r[:, None] ** 5
        )
        + pi43 * dr
    ) / (2 * omega[:, None])
    kappa = b * 1.5 * np.pi * (9 * np.pi) ** (-1 / 6) * r ** (1 / 6)
    dkappa = kappa[:, None] * dr / (6 * r[:, None])

    inner_weight_response = w[:, None] * dr + r[:, None] * dw
    active_result = np.zeros((len(r), dr.shape[1]), dtype=np.float64)
    for start in range(0, len(r), 128):
        stop = min(start + 128, len(r))
        total = np.zeros(stop - start, dtype=np.float64)
        local_kappa = np.zeros(stop - start, dtype=np.float64)
        local_omega = np.zeros(stop - start, dtype=np.float64)
        derivative = np.zeros((stop - start, dr.shape[1]), dtype=np.float64)
        for inner_start in range(0, len(r), 2048):
            inner_stop = min(inner_start + 2048, len(r))
            inner = slice(inner_start, inner_stop)
            delta = xyz[start:stop, None, :] - xyz[None, inner, :]
            distance2 = np.sum(delta**2, axis=-1)
            g = distance2 * omega[start:stop, None] + kappa[start:stop, None]
            gp = distance2 * omega[None, inner] + kappa[None, inner]
            inv = 1 / (g * gp * (g + gp))
            term = inv * (r[inner] * w[inner])[None, :]
            outer_factor = term * (1 / g + 1 / (g + gp))
            inner_factor = term * (1 / gp + 1 / (g + gp))

            total += term.sum(axis=1)
            local_kappa += outer_factor.sum(axis=1)
            local_omega += (outer_factor * distance2).sum(axis=1)
            derivative += inv @ inner_weight_response[inner]
            derivative -= inner_factor @ dkappa[inner]
            derivative -= (inner_factor * distance2) @ domega[inner]

            distance_factor = 2 * (
                outer_factor * omega[start:stop, None]
                + inner_factor * omega[None, inner]
            )
            for axis in range(3):
                position_factor = distance_factor * delta[:, :, axis]
                derivative += position_factor @ dxyz[inner, axis]
                derivative -= (
                    position_factor.sum(axis=1)[:, None]
                    * dxyz[start:stop, axis]
                )

        derivative -= local_kappa[:, None] * dkappa[start:stop]
        derivative -= local_omega[:, None] * domega[start:stop]
        active_result[start:stop] = (
            beta * dr[start:stop]
            - 0.75
            * (
                total[:, None] * dr[start:stop]
                + r[start:stop, None] * derivative
            )
        )
    result[active] = active_result
    return result


def vv10_input_data(
    mol,
    coords,
    weights,
    dm,
    *,
    unrestricted,
    weight_response=None,
    grid_owners=None,
    projection_dms=(),
):
    """Return VV10 density, nuclear Jacobian, and projected density Jacobians.

    Nuclear derivatives keep the AO density matrix fixed and include motion of
    both quadrature points and their weights. Projection matrices are symmetric
    AO density perturbations, one array of shape (directions, nao, nao) per spin.
    """
    coords = np.asarray(coords, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    dm = np.asarray(dm, dtype=np.float64)
    dm_total = dm.sum(axis=0) if unrestricted else dm
    ngrid = len(weights)
    if coords.shape != (ngrid, 3):
        raise ValueError("VV10 coordinates and weights have different grid sizes.")

    force_directions = 3 * mol.natm if weight_response is not None else 0
    projection_dms = tuple(np.asarray(x, dtype=np.float64) for x in projection_dms)
    projection_sizes = [len(x) for x in projection_dms]
    ndirection = force_directions + sum(projection_sizes)
    ni = numint.NumInt()
    rho = np.zeros((4, ngrid), dtype=np.float64)
    density = np.zeros(ngrid, dtype=np.float64)
    derivative = np.zeros((ngrid, ndirection), dtype=np.float64)

    drho = np.zeros((4, ngrid, ndirection), dtype=np.float64)
    dcoords = np.zeros((ngrid, 3, ndirection), dtype=np.float64)
    dweights = np.zeros((ngrid, ndirection), dtype=np.float64)
    if force_directions:
        grid_owners = np.asarray(grid_owners)
        weight_response = np.asarray(weight_response, dtype=np.float64)
        if grid_owners.shape != (ngrid,) or weight_response.shape != (
            mol.natm, 3, ngrid
        ):
            raise ValueError("VV10 nuclear response requires aligned grid mappings.")
        if np.any((grid_owners < -1) | (grid_owners >= mol.natm)):
            raise ValueError("VV10 grid owners must identify an atom or fixed padding.")
        dweights[:, :force_directions] = weight_response.transpose(2, 0, 1).reshape(
            ngrid, force_directions
        )
        for atom in range(mol.natm):
            for axis in range(3):
                dcoords[grid_owners == atom, axis, 3 * atom + axis] = 1

    second = ((4, 5, 6), (5, 7, 8), (6, 8, 9))
    for start in range(0, ngrid, 2048):
        stop = min(start + 2048, ngrid)
        ao = ni.eval_ao(mol, coords[start:stop], deriv=2 if force_directions else 1)
        rho_block = ni.eval_rho(mol, ao[:4], dm_total, xctype="GGA", hermi=1)
        rho[:, start:stop] = rho_block
        drho_block = drho[:, start:stop]
        if force_directions:
            ao_dm = np.einsum("xpi,ij->xpj", ao[:4], dm_total)
            for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
                moved = grid_owners[start:stop] == atom
                for axis in range(3):
                    direction = 3 * atom + axis
                    drho_block[0, :, direction] = -2 * np.einsum(
                        "pi,pi->p", ao[axis + 1, :, p0:p1], ao_dm[0, :, p0:p1]
                    )
                    drho_block[0, moved, direction] += rho_block[axis + 1, moved]
                    for component in range(3):
                        second_ao = ao[second[component][axis]]
                        drho_block[component + 1, :, direction] = -2 * (
                            np.einsum(
                                "pi,pi->p",
                                second_ao[:, p0:p1],
                                ao_dm[0, :, p0:p1],
                            )
                            + np.einsum(
                                "pi,pi->p",
                                ao[axis + 1, :, p0:p1],
                                ao_dm[component + 1, :, p0:p1],
                            )
                        )
                        drho_block[component + 1, moved, direction] += 2 * (
                            np.einsum("pi,pi->p", second_ao[moved], ao_dm[0, moved])
                            + np.einsum(
                                "pi,pi->p",
                                ao[axis + 1, moved],
                                ao_dm[component + 1, moved],
                            )
                        )

        offset = force_directions
        for projected_dm in projection_dms:
            end = offset + len(projected_dm)
            for component in range(4):
                drho_block[component, :, offset:end] = (
                    (1 if component == 0 else 2)
                    * np.einsum(
                        "pi,kij,pj->pk",
                        ao[component],
                        projected_dm,
                        ao[0],
                        optimize=True,
                    )
                )
            offset = end

    for pars, factor in ni.nlc_coeff("vv10"):
        exc, _ = numint._vv10nlc(rho, coords, rho, weights, coords, pars)
        density += factor * rho[0] * exc
        if ndirection:
            derivative += factor * _vv10_density_jvp(
                rho, coords, weights, drho, dcoords, dweights, pars
            )

    forces = derivative[:, :force_directions] if force_directions else None
    projections = []
    offset = force_directions
    for size in projection_sizes:
        projections.append(derivative[:, offset:offset + size])
        offset += size
    return density, forces, projections
