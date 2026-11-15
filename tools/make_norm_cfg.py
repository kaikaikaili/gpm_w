#!/usr/bin/env python3
"""Recompute the normalisation statistics used by the released models.

The official models were trained with the stats shipped in
/work/likai/dsts_27/norm_cfg.json.  If that file is unavailable, this script
recomputes an equivalent config from train.h5:

  * ku    : MinMax [15, 50]  -> [-1, 1]
  * ku_ka : MinMax [-2, 12]  -> [-1, 1]
  * wa    : per-level mean / std over pixels with ku > --mask-thresh

Note: recomputed wa stats may differ slightly from the training stats, which
will shift the physical values but not the model behaviour.

    python tools/make_norm_cfg.py --h5 /work/likai/dsts_27/train.h5 \
        --out configs/norm_cfg.json
"""

import argparse
import json
import os

import h5py
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", required=True)
    p.add_argument("--out", default="configs/norm_cfg.json")
    p.add_argument("--mask-thresh", type=float, default=15.0)
    return p.parse_args()


def main():
    args = parse_args()
    with h5py.File(args.h5, "r") as f:
        n = f["ku"].shape[0]
        depth = f["ku"].shape[1]
        count = np.zeros(depth, dtype=np.int64)
        s1 = np.zeros(depth, dtype=np.float64)
        s2 = np.zeros(depth, dtype=np.float64)

        for i in range(n):
            ku = f["ku"][i].astype(np.float32)
            wa = f["wa"][i].astype(np.float32)
            mask = ku > args.mask_thresh

            for z in range(depth):
                w = wa[z][mask[z]]
                if w.size:
                    count[z] += w.size
                    s1[z] += float(w.sum(dtype=np.float64))
                    s2[z] += float((w.astype(np.float64) ** 2).sum())

            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{n}")

    mean = np.divide(s1, count, out=np.zeros_like(s1), where=count > 0)
    var = np.divide(s2, count, out=np.ones_like(s2), where=count > 0) - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-12))

    cfg = {
        "ku": {"min": 15.0, "max": 50.0, "type": "minmax_minus_one"},
        "ku_ka": {"min": -2.0, "max": 12.0, "type": "minmax_minus_one"},
        "wa": [{"mean": float(m), "std": float(s)} for m, s in zip(mean, std)],
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(cfg, fh, indent=2)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
