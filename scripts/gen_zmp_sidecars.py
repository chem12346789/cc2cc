"""Rebuild missing ZMP sidecars locally from portable reference archives."""

import argparse
from pathlib import Path
import sys
from zipfile import BadZipFile

from cc2cc.utils.helper.chemistry.wb97xv_features import normalize_baseline_name
from cc2cc.utils.helper.runtime.env_var import DATA_PATH
from cc2cc.utils.parser import config_list, gen_name_args, process_config
from cc2cc.utils.zmp.zmp_constraints import regenerate_zmp_sidecars


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="*")
    parser.add_argument(
        "--gen-config", help="Select training archives from this config."
    )
    parser.add_argument("--dataset", default="gmtkn-def2")
    parser.add_argument("--basis", default="def2-QZVPPD")
    parser.add_argument(
        "--baseline",
        type=normalize_baseline_name,
        choices=("b3lyp", "wb97x_v"),
        default="b3lyp",
    )
    parser.add_argument("--mp-number", type=int, default=0)
    parser.add_argument("--mp-total", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=32)
    ov_args = parser.add_mutually_exclusive_group()
    ov_args.add_argument(
        "--skip-feature-ov",
        action="store_true",
        help="Rebuild only recorded legacy potential-response sidecars.",
    )
    ov_args.add_argument(
        "--compact-feature-ov",
        action="store_true",
        help="Build only the compact chain factors shared by OV and response training.",
    )
    args = parser.parse_args()
    if bool(args.archives) == (args.gen_config is not None):
        parser.error("provide either archive paths or --gen-config, but not both")
    if args.block_size <= 0:
        parser.error("--block-size must be positive")
    if not 0 <= args.mp_number < args.mp_total:
        parser.error("expected 0 <= --mp-number < --mp-total")

    options = {
        "block_size": args.block_size,
        "skip_feature_ov": args.skip_feature_ov,
        "compact_feature_ov": args.compact_feature_ov,
    }
    if args.gen_config is None:
        for path in args.archives:
            regenerate_zmp_sidecars(path, **options)
        return

    config = process_config(args.gen_config)
    names = gen_name_args(config_list(config, "train"), args.dataset)
    excluded = set(
        gen_name_args(
            config_list(config, "train_exclude"), args.dataset, if_exclude=True
        )
    )
    names = [name for name in names if name not in excluded]
    failed = 0
    suffix = "_wb97x_v" if args.baseline == "wb97x_v" else ""
    for name in names[args.mp_number :: args.mp_total]:
        path = DATA_PATH / f"data_{name}_{args.basis}{suffix}.npz"
        try:
            regenerate_zmp_sidecars(path, **options)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
            failed += 1
            print(f"ERROR: {path}: {error}", file=sys.stderr, flush=True)
    if failed:
        print(f"Failed to rebuild sidecars for {failed} archive(s).", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
