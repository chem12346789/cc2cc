"""Cached-reference validation and atomic NumPy archive writes."""

import copy
import os
import shutil
import stat
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def zmp_sidecar_path(directory, filename):
    """Resolve recorded paths, including locally rebuilt legacy sidecars."""
    directory = Path(directory)
    recorded = directory / str(filename)
    if recorded.is_file():
        return recorded
    return directory / "zmp_sidecars" / recorded.name


def validate_cached_reference(mol, grids, name, data, *, unrestricted):
    """Require cached molecule, spin treatment, and grid to match the current run."""
    if (
        str(data["mol"]) != mol.tostring(format="xyz")
        or int(data["charge"]) != mol.charge
        or int(data["spin"]) != mol.spin
        or bool(data["unrestricted"]) != unrestricted
    ):
        raise ValueError(
            f"{name}: cached CC reference molecule or spin treatment differs."
        )
    for key in ("coords", "weights"):
        if data[key].shape != getattr(grids, key).shape or not np.allclose(
            data[key], getattr(grids, key), rtol=0, atol=1e-12
        ):
            raise ValueError(f"{name}: cached CC reference grid differs.")


def save_npz_atomic(path, data):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, suffix=".npz", delete=False
        ) as handle:
            temporary_path = handle.name
            np.savez(handle, **data)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def update_npz_fields_atomic(path, data, *, expected_stat, drop_keys=()):
    """Replace or drop selected fields while preserving other members without unpickling."""
    def unchanged():
        current = path.stat()
        return (
            current.st_dev, current.st_ino, current.st_size,
            current.st_mtime_ns, current.st_ctime_ns,
        ) == (
            expected_stat.st_dev, expected_stat.st_ino, expected_stat.st_size,
            expected_stat.st_mtime_ns, expected_stat.st_ctime_ns,
        )

    if not unchanged():
        raise RuntimeError(f"{path}: archive changed while generating features.")
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, suffix=".npz", delete=False
        ) as handle:
            temporary_path = handle.name
        with ZipFile(path, "r") as source, ZipFile(temporary_path, "w") as output:
            names = source.namelist()
            if len(names) != len(set(names)):
                raise ValueError(f"{path}: archive contains duplicate members.")
            replaced_names = {f"{key}.npy" for key in (*data, *drop_keys)}
            output.comment = source.comment
            for info in source.infolist():
                if info.filename in replaced_names:
                    continue
                with source.open(info) as src, output.open(
                    copy.copy(info), "w", force_zip64=True
                ) as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
            for key, value in data.items():
                with output.open(f"{key}.npy", "w", force_zip64=True) as dst:
                    np.lib.format.write_array(dst, np.asarray(value), allow_pickle=False)
        os.chmod(temporary_path, stat.S_IMODE(expected_stat.st_mode))
        if not unchanged():
            raise RuntimeError(f"{path}: archive changed while generating features.")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)
