#!/usr/bin/env python3
"""Conditional 3D DDIM inference on one case."""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from microphy.data import denormalize_wa, load_case_npz, load_norm_cfg, normalize_radar, read_h5_case
from microphy.models.ddim3d import DDIMSampler, build_config
from microphy.plotting import save_case_figure


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--case", help="compact .npz exported by tools/export_*.py")
    src.add_argument("--h5", help="dataset h5 containing ku / ku_ka / wa")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--ckpt", default="weights/ddim3d_ep747.pth")
    p.add_argument("--norm-cfg", default="configs/norm_cfg.json")
    p.add_argument("--model-cfg", default="configs/ddim3d.json")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/ddim_pred.npz")
    p.add_argument("--figure", default="outputs/ddim_case.png")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.model_cfg) as f:
        model_cfg = json.load(f)

    case = load_case_npz(args.case) if args.case else read_h5_case(args.h5, args.index)
    norm_cfg = load_norm_cfg(args.norm_cfg)
    if "wa" not in norm_cfg and "w" not in norm_cfg:
        print("[warn] no 'wa' statistics in the norm config: outputs stay in normalised space")
    ku, ku_ka = normalize_radar(case["ku"], case["ku_ka"], norm_cfg)

    depth, height, width = case["ku"].shape
    cfg = build_config(model_cfg, depth, height, width)
    sampler = DDIMSampler(cfg, depth, height, width, device=args.device)
    sampler.load_checkpoint(args.ckpt, use_ema=bool(model_cfg.get("use_ema", True)))

    torch.manual_seed(args.seed)
    cond = torch.from_numpy(np.stack([ku, ku_ka])[None]).float()
    pred = sampler.sample(cond, steps=args.steps, eta=args.eta)[0, 0].cpu().numpy()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = dict(
        pred=pred,
        ku=case["ku"],
        ku_ka=case["ku_ka"],
        pred_physical=denormalize_wa(pred, norm_cfg),
    )
    if case.get("wa") is not None:
        payload["wa"] = case["wa"]
    np.savez_compressed(args.out, **payload)
    save_case_figure(case["ku"], denormalize_wa(pred, norm_cfg), case.get("wa"), path=args.figure)
    print(f"Saved prediction: {args.out}")
    print(f"Saved figure    : {args.figure}")


if __name__ == "__main__":
    main()
