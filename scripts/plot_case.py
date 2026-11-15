#!/usr/bin/env python3
"""Plot a saved prediction npz produced by predict_unet.py / predict_ddim.py."""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from microphy.plotting import save_case_figure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", required=True)
    p.add_argument("--out", default="outputs/case.png")
    args = p.parse_args()

    d = np.load(args.npz, allow_pickle=True)
    pred = d["pred_physical"] if "pred_physical" in d.files else d["pred"]
    truth = d["wa"] if "wa" in d.files and d["wa"].ndim == 3 else None
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_case_figure(d["ku"], pred, truth, path=args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
