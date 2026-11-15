#!/usr/bin/env python3
"""Export a compact case from the simulation dataset (test.h5 / valid.h5).

Run on the cluster where /work/likai/dsts_27 lives, e.g.

    python tools/export_sim_cases.py --h5 /work/likai/dsts_27/test.h5 \
        --indices 0,17 --name Lekima2019 --out-dir examples/sim

Each output npz contains ku, ku_ka, wa (raw, physical units) and mask.
"""

import argparse
import os

import h5py
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", required=True)
    p.add_argument("--indices", default="0,1", help="comma separated sample indices")
    p.add_argument("--name", required=True, help="typhoon / case name used in the file name")
    p.add_argument("--out-dir", default="examples/sim")
    p.add_argument("--list", action="store_true", help="only print dataset size")
    return p.parse_args()


def main():
    args = parse_args()
    with h5py.File(args.h5, "r") as f:
        b, depth, height, width = f["ku"].shape
        print(f"{args.h5}: B={b}, D={depth}, H={height}, W={width}")
        if args.list:
            return
        os.makedirs(args.out_dir, exist_ok=True)
        for idx in [int(i) for i in args.indices.split(",") if i.strip()]:
            ku = f["ku"][idx].astype(np.float32)
            ku_ka = f["ku_ka"][idx].astype(np.float32)
            wa = f["wa"][idx].astype(np.float32)
            out = os.path.join(args.out_dir, f"{args.name}_{idx:04d}.npz")
            np.savez_compressed(
                out,
                ku=ku,
                ku_ka=ku_ka,
                wa=wa,
                mask=ku > 15.0,
                case=args.name,
                index=idx,
            )
            print(f"saved {out}")


if __name__ == "__main__":
    main()
