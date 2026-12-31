"""Recompute saved grid-energy errors: python -m scripts.gen_check.

CLI startup honors PYTHON_BIN; otherwise it keeps a compatible interpreter
or locates the pyscf environment beside the available Conda executable.
Read train/eval molecules from configs/gen_mol2.json by default. Report errors
whose magnitude exceeds --threshold times the atom count in kcal/mol,
preserving their signs.
Warn and continue when data files are missing or malformed.
Show terminal progress on stderr and finish with outlier and summary tables on
stdout.
The current NPZ files are used, so saved reruns replace earlier results.
Use --train or --eval to check only that split; the default checks both.
Evaluation archives are checked without training-only grid or force data.
Evaluation SCF-VV10 grid and cube features are required and validated.
Use --baseline wb97x_v to validate 4-channel *_wb97x_v.npz supplements
(generated with conv_tol=1e-12, conv_tol_grad=1e-6).
Moving-grid force data and ZMP-to-CC electron density are checked for training
archives only. The density check uses the saved grid and the same criteria as
generation, with the saved B3LYP density as the baseline.
Force residuals include the SCF-VV10 mapping and use --force-threshold,
separately from kcal/mol energy errors.
Generation can optionally compare fixed-density and relaxed post-DFT VV10
gradients from cached training references with finite differences using
gen_data.py --check_post_vv10_gradient.
Optional ZMP checks validate the requested archive metadata and the compact
OV chain (.npy and .json in zmp_sidecars/), not legacy dense sidecars.
Set GEN_CONFIG to select the archive config in the ZMP sidecar launcher
(scripts/gen_data/gen_zmp_sidecars_direct.bash).
Use scripts/gen_data/gen_vv10_inputs_direct.bash --molecules NAME --check with
matching training options to verify the expected VV10-input sidecar exists.
That command reports and skips missing reference archives; it only checks
sidecars for references that are present.
ZMP generation returns the previous stage without claiming convergence when
both density difference and I-value exceed their respective best values.
The returned density is checked against the ZMP density-error criteria;
failure emits a warning but does not stop completion.
"""

import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import sys
from zipfile import BadZipFile
from zlib import error as ZlibError


def _ensure_python():
    python = os.environ.get("PYTHON_BIN")
    if not python:
        missing = [
            name for name in ("numpy", "pyscf", "torch")
            if find_spec(name) is None
        ]
        if not missing:
            return
        conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
        if conda:
            python = str(
                Path(conda).resolve().parents[1] / "envs" / "pyscf" / "bin" / "python3"
            )
        if not python or not Path(python).is_file():
            raise SystemExit(
                f"Missing Python modules: {', '.join(missing)}. "
                "Could not locate the pyscf Conda interpreter; set PYTHON_BIN "
                "to a Python executable with the project dependencies installed."
            )
        if Path(python).resolve() == Path(sys.executable).resolve():
            raise SystemExit(
                f"{python} is missing Python modules: {', '.join(missing)}."
            )
    executable = shutil.which(python)
    if executable is None:
        raise SystemExit(f"Python interpreter is not executable: {python}")
    if Path(executable).resolve() != Path(sys.executable).resolve():
        print(f"Using Python interpreter: {executable}", file=sys.stderr, flush=True)
        os.execv(executable, [executable, str(Path(__file__).resolve()), *sys.argv[1:]])


if __name__ == "__main__":
    _ensure_python()

repo_root = str(Path(__file__).resolve().parents[1])
if not sys.path or sys.path[0] != repo_root:
    sys.path.insert(0, repo_root)

import numpy as np
from pyscf import dft, gto

from cc2cc.utils.helper.chemistry.density_metrics import diff_I_value, diff_rho
from cc2cc.utils.helper.chemistry.wb97xv_features import normalize_baseline_name
from cc2cc.utils.helper.runtime.env_var import DATA_PATH, EDGE_SIZE
from cc2cc.utils.helper.units import AU2KCALMOL
from cc2cc.utils.mol import gen_mole
from cc2cc.utils.parser import config_list, gen_name_args, process_config
from cc2cc.utils.reference.reference_zmp import zmp_density_converged
from cc2cc.utils.zmp.zmp_constraints import load_zmp_ov_chain, zmp_cube_layout


def check_zmp_constraints(path, *, response=False, ov=False):
    """Validate the requested training constraint fields and sidecars."""
    with np.load(path, allow_pickle=False) as data:
        required = [
            "zmp_constraint_mo_coeff", "zmp_constraint_mo_occ",
            "zmp_constraint_baseline_vv10", "zmp_constraint_input_level",
            "zmp_constraint_cube_size", "weights",
        ]
        if response:
            required.extend((
                "zmp_observable_reference", "zmp_observable_target",
                "zmp_response_projection_rcond",
            ))
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"{path}: missing ZMP constraint fields: {missing}")
        occupations = data["zmp_constraint_mo_occ"]
        if occupations.ndim != 2 or len(occupations) not in (1, 2):
            raise ValueError(f"{path}: invalid ZMP occupation shape {occupations.shape}")
        feature_shape = (
            len(data["weights"]),
            int(data["zmp_constraint_input_level"]),
            int(data["zmp_constraint_cube_size"]),
        )
        if ov or response:
            chain = load_zmp_ov_chain(path, data)
            zmp_cube_layout(data)
            if chain.shape[:3] != feature_shape:
                raise ValueError(f"{path}: compact ZMP OV sidecar does not match the grid.")
        if response:
            reference = data["zmp_observable_reference"]
            target = data["zmp_observable_target"]
            if reference.ndim != 1 or target.shape != reference.shape:
                raise ValueError(f"{path}: invalid ZMP observable shapes")
            if not np.isfinite(reference).all() or not np.isfinite(target).all():
                raise ValueError(f"{path}: non-finite ZMP observables")
        for spin, occ in enumerate(occupations):
            keys = []
            if response:
                keys.extend((
                    f"zmp_potential_ov_s{spin}",
                    f"zmp_observable_response_s{spin}",
                    f"zmp_baseline_potential_coeff_s{spin}",
                ))
            if ov or response:
                keys.append(f"zmp_fock_ov_s{spin}")
            missing = [key for key in keys if key not in data]
            if missing:
                raise ValueError(f"{path}: missing ZMP constraint fields: {missing}")
            dimensions = (np.count_nonzero(occ == 0), np.count_nonzero(occ > 0))
            if response:
                matrix = data[f"zmp_observable_response_s{spin}"]
                baseline = data[f"zmp_baseline_potential_coeff_s{spin}"]
                potential = data[f"zmp_potential_ov_s{spin}"]
                if (
                    matrix.shape != (len(target), len(target))
                    or baseline.shape != target.shape
                    or potential.shape != (len(target), *dimensions)
                ):
                    raise ValueError(
                        f"{path}: invalid ZMP response dimensions for spin {spin}"
                    )
                if not all(np.isfinite(x).all() for x in (matrix, baseline, potential)):
                    raise ValueError(f"{path}: non-finite ZMP response for spin {spin}")
            if ov or response:
                fock = data[f"zmp_fock_ov_s{spin}"]
                if fock.shape != dimensions or not np.isfinite(fock).all():
                    raise ValueError(f"{path}: invalid ZMP OV Fock data for spin {spin}")


def calculate_errors(path, *, evaluate=False, baseline="b3lyp"):
    """Return generated energy/grid consistency errors in kcal/mol."""
    baseline = normalize_baseline_name(baseline)
    if baseline == "wb97x_v":
        energy_keys = ("e_cc", "e_dft", "energy_train")
        grid_keys = ("weights",)
        response_keys = ("grid_weight_response", "grid_weight_response_zmp")
        if not evaluate:
            energy_keys += ("e_zmp",)
            grid_keys += (
                "tol_delta_grids",
                "tol_delta_zmp_grids",
                "tol_dft_grids",
                "tol_zmp_grids",
                "exc_dft_grids",
                "exc_k_dft_grids",
                "hatree_dft_grids",
                "kin_dft_grids",
                "nuc_dft_grids",
                "ecp_dft_grids",
                "exc_zmp_grids",
                "exc_k_zmp_grids",
                "hatree_zmp_grids",
                "kin_zmp_grids",
                "nuc_zmp_grids",
                "ecp_zmp_grids",
                *response_keys,
            )
        with np.load(path, allow_pickle=False) as archive:
            if (
                "baseline_xc" in archive
                and normalize_baseline_name(str(archive["baseline_xc"])) != "wb97x_v"
            ):
                raise ValueError(
                    f"{path}: expected baseline_xc='wb97x_v', got {archive['baseline_xc']!r}"
                )
            required = set(energy_keys + grid_keys)
            if evaluate:
                required.add("rho_cube_dft")
            missing = sorted(required - set(archive.files))
            if missing:
                raise ValueError(f"{path}: missing required fields: {', '.join(missing)}")
            data = {key: archive[key] for key in energy_keys + grid_keys}
            weights = data["weights"]
            if weights.ndim != 1 or weights.size == 0:
                raise ValueError(f"{path}: weights must be a nonempty 1-D array")
            for key, value in data.items():
                if key in response_keys:
                    gradient = archive["grad_cc"]
                    if gradient.ndim != 2 or gradient.shape[1] != 3 or not gradient.shape[0]:
                        raise ValueError(f"{path}: grad_cc must have shape (natm, 3)")
                    expected_shape = (len(gradient), 3, len(weights))
                else:
                    expected_shape = () if key in energy_keys else weights.shape
                if value.shape != expected_shape:
                    raise ValueError(
                        f"{path}: {key} has shape {value.shape}; expected {expected_shape}"
                    )
                if value.dtype.kind not in "fiu":
                    raise ValueError(f"{path}: {key} must contain real numeric values")
                if not np.isfinite(value).all():
                    raise ValueError(f"{path}: {key} contains non-finite values")
            if evaluate:
                cube = archive["rho_cube_dft"]
                expected_shape = (len(weights), 4, EDGE_SIZE, EDGE_SIZE, EDGE_SIZE)
                if cube.shape != expected_shape or cube.dtype.kind != "f":
                    raise ValueError(
                        f"{path}: rho_cube_dft must be floating point with "
                        f"shape {expected_shape}, got {cube.shape} ({cube.dtype})"
                    )
                for start in range(0, len(cube), 128):
                    if not np.isfinite(cube[start:start + 128]).all():
                        raise ValueError(f"{path}: rho_cube_dft contains non-finite values")
                errors = {
                    "Error energy target": (
                        data["energy_train"] - (data["e_cc"] - data["e_dft"])
                    ),
                }
            else:
                dft_total = (
                    data["exc_dft_grids"]
                    + data["exc_k_dft_grids"]
                    + data["hatree_dft_grids"]
                    + data["kin_dft_grids"]
                    + data["nuc_dft_grids"]
                    + data["ecp_dft_grids"]
                )
                zmp_total = (
                    data["exc_zmp_grids"]
                    + data["exc_k_zmp_grids"]
                    + data["hatree_zmp_grids"]
                    + data["kin_zmp_grids"]
                    + data["nuc_zmp_grids"]
                    + data["ecp_zmp_grids"]
                )
                errors = {
                    "Error": np.sum(data["tol_delta_grids"] * weights) - (data["e_cc"] - data["e_dft"]),
                    "Error ZMP": np.sum(data["tol_delta_zmp_grids"] * weights) - (data["e_cc"] - data["e_zmp"]),
                    "Error energy target": data["energy_train"] - (data["e_cc"] - data["e_zmp"]),
                    "Error DFT grid decomposition": np.sum((dft_total - data["tol_dft_grids"]) * weights),
                    "Error ZMP grid decomposition": np.sum((zmp_total - data["tol_zmp_grids"]) * weights),
                }
        results = {}
        for label, error in errors.items():
            value = float(error * AU2KCALMOL)
            if not np.isfinite(value):
                raise ValueError(f"{path}: {label} is non-finite: {value}")
            results[label] = value
        return results

    energy_keys = (
        "e_cc", "e_dft", "e_hf", "energy_train", "e_scf_vv10", "e_post_vv10",
    )
    grid_keys = ("weights", "exc_scf_vv10_grid", "exc_post_vv10_grid")
    response_keys = ("grid_weight_response", "grid_weight_response_zmp")
    if not evaluate:
        energy_keys += ("e_zmp", "e_post_vv10_zmp")
        grid_keys += (
            "tol_delta_grids", "tol_delta_zmp_grids",
            "exc_cc_grids", "hatree_cc_grids", "kin_cc_grids", "kinl_cc_grids",
            "nuc_cc_grids", "ecp_cc_grids",
            "exc_k_hf_grids", "hatree_hf_grids", "kin_hf_grids",
            "nuc_hf_grids", "ecp_hf_grids",
            "exc_dft_grids", "exc_k_dft_grids", "hatree_dft_grids",
            "kinl_dft_grids", "nuc_dft_grids", "ecp_dft_grids",
            *response_keys,
            "exc_scf_vv10_grids", "exc_k_scf_vv10_grids",
            "hatree_scf_vv10_grids", "kin_scf_vv10_grids",
            "kinl_scf_vv10_grids", "nuc_scf_vv10_grids",
            "ecp_scf_vv10_grids", "tol_scf_vv10_grids",
            "exc_post_vv10_grid_zmp",
        )
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"{path}: expected an NPZ archive")
    with archive:
        required = set(energy_keys + grid_keys)
        if evaluate:
            required.add("rho_cube_scf_vv10")
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"{path}: missing required fields: {', '.join(missing)}")
        data = {key: archive[key] for key in energy_keys + grid_keys}
        weights = data["weights"]
        if weights.ndim != 1 or weights.size == 0:
            raise ValueError(f"{path}: weights must be a nonempty 1-D array")
        for key, value in data.items():
            if key in response_keys:
                gradient = archive["grad_cc"]
                if gradient.ndim != 2 or gradient.shape[1] != 3 or not gradient.shape[0]:
                    raise ValueError(f"{path}: grad_cc must have shape (natm, 3)")
                expected_shape = (len(gradient), 3, len(weights))
            else:
                expected_shape = () if key in energy_keys else weights.shape
            if value.shape != expected_shape:
                raise ValueError(
                    f"{path}: {key} has shape {value.shape}; expected {expected_shape}"
                )
            if value.dtype.kind not in "fiu":
                raise ValueError(f"{path}: {key} must contain real numeric values")
            if not np.isfinite(value).all():
                raise ValueError(f"{path}: {key} contains non-finite values")
        if evaluate:
            cube = archive["rho_cube_scf_vv10"]
            expected_shape = (len(weights), 7, EDGE_SIZE, EDGE_SIZE, EDGE_SIZE)
            if cube.shape != expected_shape or cube.dtype.kind != "f":
                raise ValueError(
                    f"{path}: rho_cube_scf_vv10 must be floating point with "
                    f"shape {expected_shape}, got {cube.shape} ({cube.dtype})"
                )
            for start in range(0, len(cube), 128):
                if not np.isfinite(cube[start:start + 128]).all():
                    raise ValueError(f"{path}: rho_cube_scf_vv10 contains non-finite values")
            errors = {
                "Error energy target": (
                    data["energy_train"] - (data["e_cc"] - data["e_dft"])
                ),
                "Error post-DFT VV10 energy": (
                    np.sum(data["exc_post_vv10_grid"] * weights)
                    - (data["e_post_vv10"] - data["e_dft"])
                ),
            }
            results = {}
            for label, error in errors.items():
                value = float(error * AU2KCALMOL)
                if not np.isfinite(value):
                    raise ValueError(f"{path}: {label} is non-finite: {value}")
                results[label] = value
            return results
        e_cc = data["e_cc"]
        e_dft = data["e_dft"]
        e_hf = data["e_hf"]
        e_zmp = data["e_zmp"]
        cc_kin = (
            data["exc_cc_grids"]
            + data["hatree_cc_grids"]
            + data["kin_cc_grids"]
            + data["nuc_cc_grids"]
            + data["ecp_cc_grids"]
        )
        hf_kin = (
            data["exc_k_hf_grids"]
            + data["hatree_hf_grids"]
            + data["kin_hf_grids"]
            + data["nuc_hf_grids"]
            + data["ecp_hf_grids"]
        )
        cc_kinl = (
            data["exc_cc_grids"]
            + data["hatree_cc_grids"]
            + data["kinl_cc_grids"]
            + data["nuc_cc_grids"]
            + data["ecp_cc_grids"]
        )
        dft_kinl = (
            data["exc_dft_grids"]
            + data["exc_k_dft_grids"]
            + data["hatree_dft_grids"]
            + data["kinl_dft_grids"]
            + data["nuc_dft_grids"]
            + data["ecp_dft_grids"]
        )
        scf_vv10_grid_total = (
            data["exc_scf_vv10_grids"]
            + data["exc_k_scf_vv10_grids"]
            + data["hatree_scf_vv10_grids"]
            + data["kin_scf_vv10_grids"]
            + data["nuc_scf_vv10_grids"]
            + data["ecp_scf_vv10_grids"]
            + data["exc_scf_vv10_grid"]
        )
        # Saved energy_train uses the ZMP baseline, not the DFT baseline.
        errors = {
            "Error": np.sum(data["tol_delta_grids"] * weights) - (e_cc - e_dft),
            "Error HF part": np.sum((cc_kin - hf_kin) * weights) - (e_cc - e_hf),
            "Error exc_kinl part": (
                np.sum((cc_kinl - dft_kinl) * weights) - (e_cc - e_dft)
            ),
            "Error ZMP": (
                np.sum(data["tol_delta_zmp_grids"] * weights) - (e_cc - e_zmp)
            ),
            "Error energy target": data["energy_train"] - (e_cc - e_zmp),
            "Error SCF-VV10 grid decomposition": np.sum(
                (scf_vv10_grid_total - data["tol_scf_vv10_grids"]) * weights
            ),
            "Error post-DFT VV10 energy": (
                np.sum(data["exc_post_vv10_grid"] * weights)
                - (data["e_post_vv10"] - e_dft)
            ),
            "Error ZMP post-DFT VV10 energy": (
                np.sum(data["exc_post_vv10_grid_zmp"] * weights)
                - (data["e_post_vv10_zmp"] - e_zmp)
            ),
        }
    results = {}
    for label, error in errors.items():
        value = float(error * AU2KCALMOL)
        if not np.isfinite(value):
            raise ValueError(f"{path}: {label} is non-finite: {value}")
        results[label] = value
    return results


def calculate_density_errors(path, *, name, basis, dataset):
    """Return ZMP and B3LYP density errors relative to CC on the saved grid."""
    with np.load(path, allow_pickle=False) as data:
        if "zmp_constraint_mol" in data:
            mol = gto.Mole().loads(str(data["zmp_constraint_mol"]))
        else:
            mol = gen_mole(name, basis, dataset_name=dataset)
        if (
            mol.tostring(format="xyz") != str(data["mol"])
            or mol.charge != int(data["charge"])
            or mol.spin != int(data["spin"])
        ):
            raise ValueError(f"{path}: molecule does not match the saved archive")

        grids = dft.gen_grid.Grids(mol)
        grids.coords = data["coords"]
        grids.weights = data["weights"]
        if (
            grids.weights.ndim != 1 or not grids.weights.size
            or grids.coords.shape != (len(grids.weights), 3)
            or grids.coords.dtype.kind not in "fiu"
            or grids.weights.dtype.kind not in "fiu"
            or not np.isfinite(grids.coords).all()
            or not np.isfinite(grids.weights).all()
        ):
            raise ValueError(f"{path}: invalid density quadrature grid")

        nao = mol.nao_nr()
        unrestricted = (
            bool(data["unrestricted"]) if "unrestricted" in data else mol.spin != 0
        )
        shape = (2, nao, nao) if unrestricted else (nao, nao)
        densities = {key: data[key] for key in ("dm1_cc", "dm1_zmp", "dm1_dft")}
        for key, dm in densities.items():
            if dm.shape != shape or dm.dtype.kind not in "fiu" or not np.isfinite(dm).all():
                raise ValueError(f"{path}: {key} must be real and finite with shape {shape}")

    cc, zmp, b3lyp = (densities[key] for key in ("dm1_cc", "dm1_zmp", "dm1_dft"))
    errors = (
        diff_rho(mol, zmp, cc, grids), diff_rho(mol, b3lyp, cc, grids),
        diff_I_value(mol, zmp, cc, grids), diff_I_value(mol, b3lyp, cc, grids),
    )
    if not np.isfinite(errors).all():
        raise ValueError(f"{path}: non-finite electron density errors")
    return errors


def calculate_force_errors(path, *, baseline="b3lyp"):
    """Validate force arrays and return residuals with the atom count."""
    baseline = normalize_baseline_name(baseline)
    with np.load(path, allow_pickle=False) as data:
        def read_array(key, shape):
            if key not in data:
                raise ValueError(f"{path}: missing {key}; regenerate force mappings")
            value = data[key]
            if value.shape != shape:
                raise ValueError(
                    f"{path}: {key} has shape {value.shape}; expected {shape}"
                )
            if value.dtype.kind != "f":
                raise ValueError(f"{path}: {key} must contain real floating-point values")
            for block in value:
                if not np.isfinite(block).all():
                    raise ValueError(f"{path}: {key} contains non-finite values")
            return value

        weights = data["weights"]
        if weights.ndim != 1 or weights.size == 0:
            raise ValueError(f"{path}: weights must be a nonempty 1-D array")
        ngrid = len(weights)
        grad_cc = data["grad_cc"]
        if grad_cc.ndim != 2 or grad_cc.shape[1] != 3 or not grad_cc.shape[0]:
            raise ValueError(f"{path}: grad_cc must have shape (natm, 3)")
        natm = len(grad_cc)
        grad_keys = (
            ("grad_cc", "grad_dft", "grad_zmp", "grad_cc_train")
            if baseline == "wb97x_v"
            else (
                "grad_cc", "grad_dft", "grad_dft_d3bj", "grad_zmp",
                "grad_cc_train", "grad_scf_vv10", "grad_post_vv10",
                "grad_post_vv10_zmp",
            )
        )
        gradients = {key: read_array(key, (natm, 3)) for key in grad_keys}
        errors = {
            "Gradient target (Hartree/Bohr)": float(np.max(np.abs(
                gradients["grad_cc_train"] - (gradients["grad_cc"] - gradients["grad_dft"])
            ))),
        }
        suffixes = ("dft", "zmp") if baseline == "wb97x_v" else ("dft", "zmp", "scf_vv10")
        for suffix in suffixes:
            rho_key = f"rho_cube_{suffix}"
            rho = data[rho_key]
            if (
                rho.ndim != 5 or rho.shape[0] != ngrid or rho.shape[1] == 0
                or rho.shape[2] == 0 or len(set(rho.shape[2:])) != 1
            ):
                raise ValueError(f"{path}: {rho_key} must have shape (ngrids, ninput, edge, edge, edge)")
            rho_shape = rho.shape
            del rho
            mapping_key = (
                "grad2force" if suffix == "dft" else f"grad2force_{suffix}"
            )
            mapping = read_array(
                mapping_key, (natm, rho_shape[1], ngrid, *rho_shape[2:], 3)
            )
            translation_error = 0.0
            # Bound temporary reductions for the large feature Jacobian.
            for start in range(0, ngrid, 128):
                stop = start + 128
                residual = mapping[:, :, start:stop].sum(axis=0)
                residual = residual[:, weights[start:stop] != 0]
                translation_error = max(
                    translation_error, float(np.max(np.abs(residual), initial=0))
                )
            del mapping
            errors[f"{suffix} feature translation (feature/Bohr)"] = translation_error
            response_key = (
                "grid_weight_response"
                if suffix == "dft"
                else f"grid_weight_response_{suffix}"
            )
            response = read_array(response_key, (natm, 3, ngrid))
            errors[f"{suffix} weight translation (weight/Bohr)"] = float(
                np.max(np.abs(response.sum(axis=0)))
            )
            del response
    return errors, natm


def _show_progress(completed, total):
    width = 24
    filled = width * completed // total if total else width
    percent = 100 * completed // total if total else 100
    bar = "#" * filled + "-" * (width - filled)
    print(
        f"\rChecking archives [{bar}] {percent:3d}% {completed:{len(str(total))}d}/{total}",
        file=sys.stderr, end="\n" if completed == total else "", flush=True,
    )


def _print_table(headers, rows):
    widths = [max(map(len, column)) for column in zip(headers, *rows)]
    print(" | ".join(header.ljust(width) for header, width in zip(headers, widths)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gen_config", default="gen_mol2.json")
    parser.add_argument("--dataset", default="gmtkn-def2")
    parser.add_argument("--basis", default="def2-QZVPPD")
    parser.add_argument(
        "--baseline",
        type=normalize_baseline_name,
        choices=("b3lyp", "wb97x_v"),
        default="b3lyp",
    )
    parser.add_argument("--data_dir", type=Path, default=DATA_PATH)
    split_args = parser.add_mutually_exclusive_group()
    split_args.add_argument(
        "--split", choices=("train", "eval", "both"), default="both"
    )
    split_args.add_argument(
        "--train", dest="split", action="store_const", const="train",
        help="Check only training molecules.",
    )
    split_args.add_argument(
        "--eval", dest="split", action="store_const", const="eval",
        help="Check only evaluation molecules.",
    )
    parser.add_argument(
        "--threshold", type=float, default=5e-3,
        help="Per-atom threshold; print errors above this value times atom count in kcal/mol.",
    )
    parser.add_argument(
        "--force-threshold", type=float, default=1e-6,
        help="Absolute residual threshold in each force diagnostic's displayed units.",
    )
    parser.add_argument(
        "--check-zmp-response", action="store_true",
        help="Require response metadata and the shared OV chain with its reference fingerprint.",
    )
    parser.add_argument(
        "--check-zmp-ov", action="store_true",
        help="Require the compact OV chain and matching reference-fingerprint metadata.",
    )
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold < 0:
        parser.error("--threshold must be finite and nonnegative")
    if not np.isfinite(args.force_threshold) or args.force_threshold < 0:
        parser.error("--force-threshold must be finite and nonnegative")
    config = process_config(args.gen_config)
    splits = ("train", "eval") if args.split == "both" else (args.split,)
    configured_names = [
        name for split in splits for name in config_list(config, split)
    ]
    names = gen_name_args(configured_names, args.dataset)
    training_names = set()
    if "train" in splits:
        training_names.update(gen_name_args(config_list(config, "train"), args.dataset))
        training_names.difference_update(
            gen_name_args(
                config_list(config, "train_exclude"), args.dataset, if_exclude=True
            )
        )
    evaluation_names = set(
        gen_name_args(config_list(config, "eval"), args.dataset)
    ) if "eval" in splits else set()
    names = [
        name for name in names if name in training_names or name in evaluation_names
    ]
    checked = missing = invalid = outlier_molecules = density_outliers = 0
    outliers = []
    outliers_by_label = {}
    force_outliers_by_label = {}
    show_progress = sys.stderr.isatty()
    total = len(names)
    warning_prefix = "\n" if show_progress else ""
    suffix = "_wb97x_v" if args.baseline == "wb97x_v" else ""
    for completed, name in enumerate(names):
        if show_progress:
            _show_progress(completed, total)
        path = args.data_dir / f"data_{name}_{args.basis}{suffix}.npz"
        if not path.is_file():
            missing += 1
            print(
                f"{warning_prefix}Warning: {name}: missing generated data file: {path}",
                file=sys.stderr,
                flush=True,
            )
            continue
        try:
            evaluate = name not in training_names
            errors = calculate_errors(path, evaluate=evaluate, baseline=args.baseline)
            if evaluate:
                with np.load(path, allow_pickle=False) as data:
                    natm = int(str(data["mol"]).partition("\n")[0])
                if natm <= 0:
                    raise ValueError(f"{path}: mol must have a positive atom count")
                force_errors = {}
                density_errors = None
            else:
                density_errors = calculate_density_errors(
                    path, name=name, basis=args.basis, dataset=args.dataset
                )
                force_errors, natm = calculate_force_errors(path, baseline=args.baseline)
                if args.check_zmp_response or args.check_zmp_ov:
                    check_zmp_constraints(
                        path, response=args.check_zmp_response, ov=args.check_zmp_ov
                    )
        except (OSError, ValueError, KeyError, EOFError, BadZipFile, ZlibError) as error:
            invalid += 1
            print(
                f"{warning_prefix}Warning: {name}: invalid generated data file: {path}: {error}",
                file=sys.stderr,
                flush=True,
            )
            continue
        checked += 1
        has_outlier = False
        threshold = args.threshold * natm
        for label, error in errors.items():
            outliers_by_label.setdefault(label, 0)
            if abs(error) > threshold:
                has_outlier = True
                outliers_by_label[label] += 1
                outliers.append((name, f"{label} (kcal/mol)", str(error), f"{threshold:g}"))
        for label, error in force_errors.items():
            force_outliers_by_label.setdefault(label, 0)
            if abs(error) > args.force_threshold:
                has_outlier = True
                force_outliers_by_label[label] += 1
                outliers.append((name, label, str(error), f"{args.force_threshold:g}"))
        if density_errors is not None and not zmp_density_converged(*density_errors):
            has_outlier = True
            density_outliers += 1
            zmp_rho, dft_rho, zmp_i, dft_i = density_errors
            dft_label = "wB97X-V" if args.baseline == "wb97x_v" else "B3LYP"
            outliers.append((
                name, "ZMP-to-CC density difference (electrons)",
                f"{zmp_rho:.3e}", f"{dft_label}: {dft_rho:.3e}",
            ))
            outliers.append((
                name, "ZMP-to-CC density I-value",
                f"{zmp_i:.3e}", f"{dft_label}: {dft_i:.3e}",
            ))
        outlier_molecules += int(has_outlier)
    if show_progress:
        _show_progress(total, total)
    outlier_diagnostics = (
        sum(outliers_by_label.values()) + sum(force_outliers_by_label.values())
        + density_outliers
    )
    if outliers:
        print("Outliers")
        _print_table(("Molecule", "Diagnostic", "Value", "Limit / baseline"), outliers)
        print()
    print(f"Summary ({args.split})")
    counts = (total, checked, missing, invalid, outlier_molecules, outlier_diagnostics)
    _print_table(
        ("Requested", "Checked", "Missing", "Invalid",
         "Outlier molecules", "Outlier diagnostics"),
        [tuple(map(str, counts))],
    )
    diagnostic_counts = [
        (label, str(count), f"|error| > {args.threshold:g} kcal/mol per atom")
        for label, count in outliers_by_label.items()
    ]
    diagnostic_counts.extend(
        (label, str(count), f"|error| > {args.force_threshold:g}")
        for label, count in force_outliers_by_label.items()
    )
    if "train" in splits:
        diagnostic_counts.append(
            ("ZMP-to-CC density", str(density_outliers), "Outside generation tolerances")
        )
    if diagnostic_counts:
        print()
        _print_table(("Diagnostic", "Outliers", "Criterion"), diagnostic_counts)


if __name__ == "__main__":
    main()
