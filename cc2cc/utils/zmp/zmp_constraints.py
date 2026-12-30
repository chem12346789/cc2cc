"""Fixed-reference orbital and compact observable constraints for generation."""

from hashlib import blake2b
from pathlib import Path
import json
import os
import tempfile

import numpy as np

from cc2cc.utils.helper.runtime.env_var import EDGE_LEN, EDGE_SIZE
from cc2cc.utils.helper.runtime.archive import zmp_sidecar_path
from cc2cc.utils.helper.chemistry.tensor_helper import parallel_einsum
from cc2cc.utils.helper.chemistry.wb97xv_features import normalize_baseline_name


def _archive_feature_xc(data):
    if "zmp_constraint_feature_xc" in data:
        return normalize_baseline_name(
            str(np.asarray(data["zmp_constraint_feature_xc"]).item())
        )
    if "zmp_constraint_baseline_xc" in data:
        baseline = str(np.asarray(data["zmp_constraint_baseline_xc"]).item()).lower()
        if baseline in ("wb97x_v", "wb97x-v"):
            return "wb97x_v"
    return "b3lyp"


def _zmp_ov_chain_path(archive_path):
    return archive_path.parent / "zmp_sidecars" / f"{archive_path.stem}_ov_chain_v1.npy"


def _zmp_ov_chain_fingerprint(data):
    # The archive can be backfilled without changing its name.
    digest = blake2b(digest_size=16)
    for field in ("mol", "dm", "coords", "cube_type", "cube_size", "edge_len", "input_level"):
        key = f"zmp_constraint_{field}"
        if key not in data:
            raise ValueError(f"Missing ZMP OV metadata {key}.")
        value = np.asarray(data[key])
        digest.update(str((value.shape, value.dtype.str)).encode("ascii"))
        digest.update(value.tobytes())
    feature_xc = _archive_feature_xc(data)
    if feature_xc != "b3lyp":
        digest.update(feature_xc.encode("ascii"))
    return digest.hexdigest()


def load_zmp_ov_chain(archive_path, data):
    """Map the fixed density-feature derivatives without loading the entire grid."""
    path = _zmp_ov_chain_path(archive_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{archive_path}: missing compact ZMP OV sidecar {path}; rebuild with "
            "python -m scripts.gen_zmp_sidecars --compact-feature-ov."
        )
    metadata_path = path.with_suffix(".json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"{path}: missing OV chain metadata {metadata_path}.")
    with metadata_path.open() as handle:
        metadata = json.load(handle)
    if metadata.get("reference_fingerprint") != _zmp_ov_chain_fingerprint(data):
        raise ValueError(
            f"{path}: stale OV chain; move the .npy and .json files aside and rebuild."
        )
    chain = np.load(path, mmap_mode="c", allow_pickle=False)
    expected = (
        len(data["zmp_constraint_coords"]),
        int(data["zmp_constraint_input_level"]),
        int(data["zmp_constraint_cube_size"]),
        len(data["zmp_constraint_mo_occ"]),
        4,
    )
    if chain.shape != expected or chain.dtype != np.float64:
        raise ValueError(f"{archive_path}: invalid compact ZMP OV sidecar {path}.")
    return chain


def zmp_cube_layout(data):
    """Validate that the saved cube can be reconstructed with the local settings."""
    if not np.isclose(float(data["zmp_constraint_edge_len"]), EDGE_LEN, rtol=0, atol=1e-15):
        raise ValueError("Saved ZMP cube spacing differs from DFT2CC_EDGE_LEN.")
    cube_type = str(data["zmp_constraint_cube_type"])
    cube_size = int(data["zmp_constraint_cube_size"])
    if cube_size != {"cube": EDGE_SIZE**3, "cube5": 5, "center": 1}.get(cube_type):
        raise ValueError("Saved ZMP cube layout differs from the local cube layout.")
    return cube_type, cube_size


def zmp_response_projection(data, spin, ov_shape):
    """Map an OV Fock correction to the saved compact potential basis."""
    key = f"zmp_potential_ov_s{spin}"
    potential = np.asarray(data[key], dtype=np.float64)
    if potential.ndim != 3 or potential.shape[1:] != ov_shape:
        raise ValueError(f"{key} has inconsistent orbital dimensions.")
    return np.linalg.pinv(
        potential.reshape(len(potential), -1).T,
        rcond=float(data["zmp_response_projection_rcond"]),
    )


def _observable_operators(mol, grids, ni, block_size):
    pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    with mol.with_common_orig(np.zeros(3, dtype=np.float64)):
        dipole = -mol.intor_symmetric("int1e_r", comp=3)
        second = mol.intor("int1e_rr", comp=9).reshape(3, 3, mol.nao, mol.nao)
    projections = np.zeros((mol.natm, mol.nao, mol.nao), dtype=np.float64)
    centers = mol.atom_coords()
    for start in range(0, len(grids.coords), block_size):
        stop = start + block_size
        coords = grids.coords[start:stop]
        ao = ni.eval_ao(mol, coords)
        gaussian = np.exp(-np.sum((centers[:, None] - coords) ** 2, axis=2))
        projections += parallel_einsum(
            "gp,g,gq,kg->kpq", ao, grids.weights[start:stop], ao, gaussian,
        )
    operators = np.concatenate(
        (dipole, np.array([second[i, j] for i, j in pairs]), projections)
    )
    labels = ["dipole_x", "dipole_y", "dipole_z"]
    labels += ["moment_" + "xyz"[i] + "xyz"[j] for i, j in pairs]
    labels += [f"atom_gaussian_{i}" for i in range(mol.natm)]
    nuclear = np.zeros(len(labels), dtype=np.float64)
    nuclear[:3] = mol.atom_charges() @ centers
    return operators, np.array(labels), nuclear


def get_zmp_constraint_data(mf, grids, dm_zmp, dm_target, cache_prefix, args):
    """Generate optional float64 caches without changing the reference density.

    Only explicitly requested legacy orbital Jacobians are written here.
    Compact training sidecars are built separately from the saved metadata.
    """
    feature_ov = getattr(args, "zmp_feature_ov", False)
    response = getattr(args, "zmp_observable_response", True)
    response_vv10 = getattr(args, "zmp_response_vv10", False)
    metadata_only = getattr(args, "zmp_constraint_metadata", False)
    if response_vv10 and not response:
        raise ValueError("--zmp_response_vv10 requires --zmp_observable_response true.")
    if not (feature_ov or response or metadata_only):
        return {}
    block_size = getattr(args, "zmp_response_block_size", 32)
    gap_floor = getattr(args, "zmp_response_gap_floor", 1e-3)
    if block_size <= 0 or gap_floor <= 0:
        raise ValueError("ZMP response block size and gap floor must be positive.")
    mol = mf.mol
    overlap = np.asarray(mf.get_ovlp(), dtype=np.float64)
    density_energy, coeff = mf.eig(-overlap @ dm_zmp @ overlap, overlap)
    occ = mf.get_occ(density_energy, coeff)
    fock = mf.get_hcore() + mf.get_veff(mol, dm_zmp)
    if response_vv10:
        dm_total = dm_zmp if dm_zmp.ndim == 2 else dm_zmp.sum(axis=0)
        _, _, vnlc = mf._numint.nr_nlc_vxc(mol, grids, "vv10", dm_total)
        fock = fock + vnlc
    restricted = dm_zmp.ndim == 2
    coeffs = np.array([coeff] if restricted else coeff, dtype=np.float64)
    occs = np.array([occ] if restricted else occ, dtype=np.float64)
    focks = np.array([fock] if restricted else fock, dtype=np.float64)
    densities = np.array([dm_zmp] if restricted else dm_zmp, dtype=np.float64)
    energies = np.zeros_like(occs)
    for spin, (c, n, f, dm, e) in enumerate(zip(coeffs, occs, focks, densities, energies)):
        if not np.allclose((c * n) @ c.T, dm, rtol=0, atol=1e-7):
            raise ValueError("ZMP response requires an integer-occupation determinant.")
        for selected in (n > 0, n == 0):
            block = c[:, selected]
            e[selected], rotation = np.linalg.eigh(block.T @ f @ block)
            c[:, selected] = block @ rotation
        if response and np.any(e[n == 0, None] - e[None, n > 0] <= 0):
            raise ValueError(
                f"Nonpositive baseline occupied/virtual gap in spin {spin}; "
                "the fixed-reference response is not well-defined."
            )

    density_fit = getattr(mf, "with_df", None)
    data = {
        "zmp_constraint_version": 1,
        "zmp_constraint_mol": mol.dumps(),
        "zmp_constraint_overlap": overlap,
        "zmp_constraint_dm": densities,
        "zmp_constraint_fock": focks,
        "zmp_constraint_mo_coeff": coeffs,
        "zmp_constraint_mo_occ": occs,
        "zmp_constraint_mo_energy": energies,
        "zmp_constraint_coords": grids.coords,
        "zmp_constraint_weights": grids.weights,
        "zmp_constraint_grid_level": grids.level,
        "zmp_constraint_cube_type": grids.cube_type,
        "zmp_constraint_cube_size": grids.cube_size,
        "zmp_constraint_edge_len": EDGE_LEN,
        "zmp_constraint_input_level": grids.input_level,
        "zmp_constraint_feature_xc": normalize_baseline_name(
            getattr(grids, "feature_xc", "b3lyp")
        ),
        "zmp_constraint_baseline_xc": mf.xc,
        "zmp_constraint_baseline_density_fit": density_fit is not None,
        "zmp_constraint_baseline_vv10": response_vv10,
        "zmp_constraint_baseline_auxmol": (
            density_fit.auxmol.dumps() if density_fit is not None else ""
        ),
        "zmp_constraint_baseline_grid_coords": mf.grids.coords,
        "zmp_constraint_baseline_grid_weights": mf.grids.weights,
        "zmp_constraint_jacobian_convention": "dfeature/dkappa_ai; dP=n*(Cv*kappa*Co.T+h.c.)",
    }
    if response:
        operators, labels, nuclear = _observable_operators(
            mol, grids, mf._numint, block_size
        )
        total_ref = densities.sum(axis=0)
        total_target = dm_target if restricted else dm_target.sum(axis=0)
        data.update({
            "zmp_observable_labels": labels,
            "zmp_observable_operators": operators,
            "zmp_observable_nuclear": nuclear,
            "zmp_observable_reference": parallel_einsum("kpq,qp->k", operators, total_ref) + nuclear,
            "zmp_observable_target": parallel_einsum("kpq,qp->k", operators, total_target) + nuclear,
            "zmp_response_gap_floor": gap_floor,
            "zmp_response_projection_rcond": 1e-10,
            "zmp_response_model": "independent_particle; block_diagonal_baseline_fock; no_induced_Hxc",
            "zmp_response_origin_bohr": np.zeros(3, dtype=np.float64),
            "zmp_response_gaussian_width_bohr": 1.0,
        })

    if metadata_only and not (feature_ov or response):
        for spin, (c, n, f, e) in enumerate(
            zip(coeffs, occs, focks, energies)
        ):
            occupied = n > 0
            gaps = e[~occupied, None] - e[None, occupied]
            data[f"zmp_fock_ov_s{spin}"] = (
                c[:, ~occupied].T @ f @ c[:, occupied]
            )
            data[f"zmp_gap_s{spin}"] = gaps
        return data

    prefix = Path(cache_prefix)
    for spin, (c, n, f, e) in enumerate(zip(coeffs, occs, focks, energies)):
        occupied = n > 0
        co, cv = c[:, occupied], c[:, ~occupied]
        occupation = 2.0 if restricted else 1.0
        gaps = e[~occupied, None] - e[None, occupied]
        fock_ov = cv.T @ f @ co
        data[f"zmp_fock_ov_s{spin}"] = fock_ov
        data[f"zmp_gap_s{spin}"] = gaps
        if response:
            potential_ov = parallel_einsum("pa,kpq,qi->kai", cv, operators, co)
            data[f"zmp_potential_ov_s{spin}"] = potential_ov
            projection = zmp_response_projection(data, spin, fock_ov.shape)
            data[f"zmp_baseline_potential_coeff_s{spin}"] = projection @ fock_ov.ravel()
            data[f"zmp_observable_response_s{spin}"] = -2 * occupation * parallel_einsum(
                "mai,kai,ai->mk", potential_ov, potential_ov,
                1 / np.maximum(gaps, gap_floor),
            )
        if feature_ov:
            data[f"zmp_feature_ov_file_s{spin}"] = (
                f"zmp_sidecars/{prefix.name}_feature_ov_s{spin}.npy"
            )
    paths = {
        key: prefix.parent / value for key, value in data.items()
        if key.startswith("zmp_feature_ov_file_s")
    }
    if paths:
        _write_zmp_sidecars(mol, grids, mf._numint, data, paths, block_size)
    return data


def _write_zmp_sidecars(mol, grids, ni, data, paths, block_size, *, overwrite=True):
    coeffs = data["zmp_constraint_mo_coeff"]
    occs = data["zmp_constraint_mo_occ"]
    restricted = len(occs) == 1
    dm = data["zmp_constraint_dm"]
    dm_zmp = dm[0] if restricted else dm
    occupation = 2.0 if restricted else 1.0
    shape = (len(grids.coords), grids.input_level, grids.cube_size)
    pending = []

    def create_map(path, shape):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=path.name + ".", suffix=".partial",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        pending.append((temporary, path))
        return np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.float64, shape=shape,
        )

    try:
        chain_map = (
            create_map(paths["ov_chain"], shape + (len(occs), 4))
            if "ov_chain" in paths else None
        )
        spin_maps = []
        for spin, (c, n) in enumerate(zip(coeffs, occs)):
            co, cv = c[:, n > 0], c[:, n == 0]
            maps = {}
            projection = None
            for kind, key in (
                ("ov", f"zmp_feature_ov_file_s{spin}"),
                ("potential", f"zmp_potential_feature_file_s{spin}"),
            ):
                if key not in paths:
                    continue
                if kind == "potential":
                    potential_ov = data[f"zmp_potential_ov_s{spin}"]
                    projection = zmp_response_projection(data, spin, (cv.shape[1], co.shape[1]))
                    trailing = (len(potential_ov),)
                else:
                    trailing = (cv.shape[1], co.shape[1])
                maps[kind] = create_map(paths[key], shape + trailing)
            if maps:
                spin_maps.append((spin, co, cv, projection, maps))
        if not pending:
            return
        for start in range(0, len(grids.coords), block_size):
            stop = min(start + block_size, len(grids.coords))
            cube = grids.gen_cube(mol, dm_zmp, grids.coords[start:stop])
            generate = cube.gen_cube_rho_rks if restricted else cube.gen_cube_rho_uks
            _, chain, ao = generate(ni, dm_zmp, ao_deriv=1)
            chain = chain.reshape(grids.input_level, len(occs), 4, -1)
            if chain_map is not None:
                chain_map[start:stop] = chain.reshape(
                    grids.input_level, len(occs), 4, stop - start, grids.cube_size
                ).transpose(3, 0, 4, 1, 2)
            for spin, co, cv, projection, maps in spin_maps:
                ao_occ = ao[:4] @ co
                ao_vir = ao[:4] @ cv
                # The gradient channel differentiates both AO factors; the value
                # channel is already included by the first contraction.
                jac = parallel_einsum(
                    "fdg,dga,gi->fgai", chain[:, spin], ao_vir, ao_occ[0],
                )
                jac += parallel_einsum(
                    "fdg,ga,dgi->fgai", chain[:, spin, 1:], ao_vir[0], ao_occ[1:],
                )
                jac *= 2 * occupation
                jac = jac.reshape(
                    grids.input_level, stop - start, grids.cube_size,
                    cv.shape[1], co.shape[1],
                ).transpose(1, 0, 2, 3, 4)
                if "ov" in maps:
                    maps["ov"][start:stop] = jac
                if projection is not None:
                    maps["potential"][start:stop] = parallel_einsum(
                        "ka,cfqa->cfqk", projection,
                        jac.reshape(*jac.shape[:3], -1),
                    ) / (2 * occupation)
        if chain_map is not None:
            chain_map.flush()
            metadata_path = paths["ov_chain"].with_suffix(".json")
            with tempfile.NamedTemporaryFile(
                mode="w", dir=metadata_path.parent, prefix=metadata_path.name + ".",
                suffix=".partial", delete=False,
            ) as handle:
                pending.insert(0, (Path(handle.name), metadata_path))
                json.dump(
                    {"reference_fingerprint": _zmp_ov_chain_fingerprint(data)}, handle
                )
                handle.write("\n")
        for _, _, _, _, spin_arrays in spin_maps:
            for array in spin_arrays.values():
                array.flush()
        for temporary, path in pending:
            if overwrite:
                temporary.replace(path)
            else:
                # Publish without replacing a file another job has just created.
                os.link(temporary, path)
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)


def regenerate_zmp_sidecars(
    archive_path, *, block_size=32, skip_feature_ov=False, compact_feature_ov=False,
):
    """Rebuild missing recorded sidecars using saved orbitals, without SCF or NPZ writes."""
    from pyscf import dft, gto
    from cc2cc.utils.Grids import Grid

    if block_size <= 0:
        raise ValueError("ZMP sidecar block size must be positive.")
    if skip_feature_ov and compact_feature_ov:
        raise ValueError("Cannot both skip OV sidecars and request compact OV sidecars.")
    archive_path = Path(archive_path)
    with np.load(archive_path, allow_pickle=False) as archive:
        data = {
            key: archive[key] for key in archive.files
            if key.startswith((
                "zmp_constraint_", "zmp_potential_", "zmp_feature_ov_file_s", "zmp_fock_ov_s"
            ))
            or key == "zmp_response_projection_rcond"
        }
    keys = [
        key for key in data
        if key.startswith(("zmp_feature_ov_file_s", "zmp_potential_feature_file_s"))
    ]
    if not keys and not compact_feature_ov:
        raise ValueError(
            f"{archive_path}: no recorded ZMP sidecars; backfill constraint metadata "
            "with gen_data.py --if_continue true first."
        )
    if compact_feature_ov:
        path = _zmp_ov_chain_path(archive_path)
        required = ["zmp_constraint_mo_coeff", "zmp_constraint_mo_occ"]
        if "zmp_constraint_mo_occ" in data:
            required.extend(f"zmp_fock_ov_s{spin}" for spin in range(len(data["zmp_constraint_mo_occ"])))
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"{archive_path}: missing ZMP OV metadata {missing}.")
        if path.is_file():
            load_zmp_ov_chain(archive_path, data)
            paths = {}
        else:
            paths = {"ov_chain": path}
    else:
        paths = {
            key: archive_path.parent / "zmp_sidecars" / Path(str(data[key])).name
            for key in keys
            if not (skip_feature_ov and key.startswith("zmp_feature_ov_file_"))
            and not zmp_sidecar_path(archive_path.parent, data[key]).is_file()
        }
    if not paths:
        print(
            f"SKIP: {archive_path} no requested missing ZMP sidecars to rebuild.",
            flush=True,
        )
        return
    cube_type, cube_size = zmp_cube_layout(data)
    mol = gto.Mole().loads(str(data["zmp_constraint_mol"]))
    # Initialize only the PySCF container: use saved centers, never rebuild the grid.
    grids = Grid.__new__(Grid)
    dft.gen_grid.Grids.__init__(grids, mol)
    grids.level = int(data["zmp_constraint_grid_level"])
    grids.input_level = int(data["zmp_constraint_input_level"])
    grids.feature_xc = _archive_feature_xc(data)
    grids.cube_type = cube_type
    grids.cube_size = cube_size
    grids.coords = data["zmp_constraint_coords"]
    grids.weights = data["zmp_constraint_weights"]
    _write_zmp_sidecars(
        mol, grids, dft.numint.NumInt(), data, paths, block_size, overwrite=False
    )
    print(f"REBUILT: {archive_path} ({len(paths)} ZMP sidecars).", flush=True)
