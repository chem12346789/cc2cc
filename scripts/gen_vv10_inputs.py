"""Precompute or check the VV10-input NPY sidecars used by training."""

import argparse
from functools import partial
import sys

from cc2cc.utils.DataBaseVV10 import DataBaseVV10
from cc2cc.utils.helper.model.data_processing import process_input
from cc2cc.utils.helper.runtime.env_var import DATA_PATH, EDGE_SIZE
from cc2cc.utils.parser import config_list, gen_name_args, process_config, str2bool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--gen-config", help="Select molecules from this config.")
    selection.add_argument("--molecules", nargs="+", help="Select named molecules.")
    parser.add_argument("--split", choices=("train", "eval"), default="train")
    parser.add_argument("--dataset", default="gmtkn-def2")
    parser.add_argument("--basis", default="def2-QZVPPD")
    parser.add_argument("--grid-level", type=int, default=4)
    parser.add_argument("--md-number", type=int, default=0)
    parser.add_argument("--mp-number", type=int, default=0)
    parser.add_argument("--mp-total", type=int, default=1)
    parser.add_argument(
        "--rho-input",
        default="dft_post_vv10",
        choices=(
            "dft",
            "dft_d3bj",
            "dft_d3bj_1",
            "dft_scf_vv10",
            "dft_post_vv10",
            "zmp",
            "zmp_vv10",
        ),
    )
    parser.add_argument("--if-grad", type=str2bool, default=True)
    parser.add_argument("--if-zmp-response", type=str2bool, default=False)
    parser.add_argument(
        "--check", action="store_true", help="Require existing caches; do not write."
    )
    args = parser.parse_args()
    if not 0 <= args.mp_number < args.mp_total:
        parser.error("expected 0 <= --mp-number < --mp-total")
    if args.md_number < 0:
        parser.error("--md-number must be nonnegative")
    if args.if_zmp_response and args.rho_input not in ("zmp", "zmp_vv10"):
        parser.error("--if-zmp-response requires --rho-input zmp or zmp_vv10")

    selected = args.molecules
    excluded = set()
    if args.gen_config is not None:
        config = process_config(args.gen_config)
        selected = config_list(config, args.split)
        excluded = set(
            gen_name_args(
                config_list(config, f"{args.split}_exclude"),
                args.dataset,
                if_exclude=True,
            )
        )
    names = [
        name for name in gen_name_args(selected, args.dataset) if name not in excluded
    ]
    if not names:
        parser.error(f"no molecules selected for the {args.split} split")
    names = names[args.mp_number :: args.mp_total]
    if not names:
        print(f"No molecules assigned to shard {args.mp_number}/{args.mp_total}.")
        return

    missing = []
    for name in names:
        for frame in range(args.md_number + 1):
            suffix = f"_{frame}" if frame else ""
            path = DATA_PATH / f"data_{name}_{args.basis}{suffix}.npz"
            if not path.is_file():
                missing.append(str(path))
    if len(missing) == len(names) * (args.md_number + 1):
        print(
            "Warning: no reference archives available for "
            f"shard {args.mp_number}/{args.mp_total}; skipping:\n" + "\n".join(missing),
            file=sys.stderr,
        )
        return

    args.precision = "float64"
    args.normal_type = "none"
    args.append_mol0 = 0
    args.distributed = False
    args.if_abs = False
    DataBaseVV10(
        names,
        args,
        shuffle=False,
        if_eval=args.split == "eval",
        verbose=True,
        process_input=partial(
            process_input, cube_type="cube", input_level=5, cube_size=EDGE_SIZE**3
        ),
        cache_only=True,
        require_cache=args.check,
    )


if __name__ == "__main__":
    main()
