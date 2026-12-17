"""Run energy-only SCF baselines on the rotation-validation geometries."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from pyscf import dft, gto
from pyscf.dft import gen_grid, radi


BASIS = "def2-QZVPPD"
DATASET = (
    Path(__file__).resolve().parents[1] / "cc2cc/utils/mol_dataset/rotation-def2.json"
)


def _scf_factory(method):
    if method == "skala":
        import torch
        from skala.functional import load_functional
        from skala.gpu4pyscf import SkalaRKS, SkalaUKS

        xc = load_functional("skala-1.1", device=torch.device("cuda:0"))

        def make_skala(mol, *, unrestricted):
            scf_class = SkalaUKS if unrestricted else SkalaRKS
            return scf_class(mol, xc, with_density_fit=True, with_dftd3=False)

        return make_skala

    numint = None
    if method == "dm21":
        import density_functional_approximation_dm21 as dm21

        numint = dm21.NeuralNumInt(dm21.Functional.DM21)

    def make_pyscf(mol, *, unrestricted):
        scf_class = dft.UKS if unrestricted else dft.RKS
        mf = scf_class(mol).density_fit()
        if numint is None:
            mf.xc = "b3lyp"
        else:
            mf._numint = numint
        return mf

    return make_pyscf


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("b3lyp", "dm21", "skala"))
    parser.add_argument("--output", required=True, type=Path, help="New CSV path")
    parser.add_argument("--molecules", nargs="+", help="Select specific geometries")
    args = parser.parse_args(argv)

    dataset = json.loads(DATASET.read_text())
    names = args.molecules or dataset["molecule_Rotation"]
    unknown = set(names) - set(dataset["molecule_Rotation"])
    if unknown:
        parser.error(f"Unknown rotation geometries: {', '.join(sorted(unknown))}")
    if len(names) != len(set(names)):
        parser.error("Rotation geometry names must be distinct")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    make_scf = _scf_factory(args.method)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with args.output.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("name", "scf_ene", "converged"))
        print(
            f"Method: {args.method}; basis: {BASIS}; grid level: 4; CSV: {args.output}",
            flush=True,
        )
        for name in names:
            print(f"RUN: {name}_{BASIS}", flush=True)
            spin = dataset["spin"][name]
            mol = gto.M(
                atom=dataset[name], unit="Angstrom", basis=BASIS,
                spin=spin, charge=dataset["charge"][name], verbose=4,
            )
            mf = make_scf(mol, unrestricted=spin != 0)
            # Keep each backend's grid layout, but match E3T-DFT's quadrature.
            mf.grids.level = 4
            mf.grids.radi_method = radi.gauss_chebyshev
            mf.grids.becke_scheme = gen_grid.original_becke
            mf.grids.atomic_radii = None
            mf.grids.radii_adjust = None
            mf.grids.prune = None
            mf.small_rho_cutoff = 0
            mf.conv_tol = 1e-7
            mf.conv_tol_grad = 1e-3
            mf.max_cycle = 50
            mf.kernel()
            if not mf.converged:
                print(f"{name}: retrying SCF with level shift 1.0", flush=True)
                mf.level_shift = 1.0
                mf.max_cycle = 250 if spin != 0 else 50
                mf.kernel()
            energy = float(mf.e_tot)
            if not math.isfinite(energy):
                raise ValueError(f"{name}: nonfinite SCF energy")
            writer.writerow((f"{name}_{BASIS}", energy, bool(mf.converged)))
            output.flush()
            if not mf.converged:
                failures += 1
                print(f"{name}: SCF failed to converge", file=sys.stderr, flush=True)
            del mf, mol
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
