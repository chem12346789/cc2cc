"""Rebuild missing ZMP sidecars locally from portable reference archives."""

import argparse
from pathlib import Path

from cc2cc.utils.zmp.zmp_constraints import regenerate_zmp_sidecars


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--block-size", type=int, default=32)
    args = parser.parse_args()
    for path in args.archives:
        regenerate_zmp_sidecars(path, block_size=args.block_size)


if __name__ == "__main__":
    main()
