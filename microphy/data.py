"""Normalisation and case loading utilities."""

import json
import os

import numpy as np

# 27 retrieval levels (metres above ground), matching the training dataset.
LEVELS_M = np.array([
    150, 300, 450, 600, 750, 900, 1050, 1200, 1500, 1800, 2100, 2400,
    2700, 3000, 3300, 3900, 4500, 5100, 5700, 6300, 6900, 7800, 8700,
    9600, 10500, 11400, 12600,
], dtype=np.float32)

DEFAULT_NORM_CFG = {
    "ku": {"min": 15.0, "max": 50.0, "type": "minmax_minus_one"},
    "ku_ka": {"min": -2.0, "max": 12.0, "type": "minmax_minus_one"},
}


def load_norm_cfg(path=None):
    cfg = json.loads(json.dumps(DEFAULT_NORM_CFG))
    if path is not None and os.path.exists(path):
        with open(path, "r") as f:
            cfg.update(json.load(f))
    return cfg


def normalize_radar(ku, ku_ka, norm_cfg):
    """Match the training pipeline: MinMax -> [0, 1] -> [-1, 1]."""
    ku = np.asarray(ku, dtype=np.float32)
    ku_ka = np.asarray(ku_ka, dtype=np.float32)
    if "ku" in norm_cfg:
        c = norm_cfg["ku"]
        ku = (ku - c["min"]) / (c["max"] - c["min"])
        if c.get("type") == "minmax_minus_one":
            ku = 2.0 * ku - 1.0
    if "ku_ka" in norm_cfg:
        c = norm_cfg["ku_ka"]
        ku_ka = (ku_ka - c["min"]) / (c["max"] - c["min"])
        if c.get("type") == "minmax_minus_one":
            ku_ka = 2.0 * ku_ka - 1.0
    return ku, ku_ka


def denormalize_wa(wa, norm_cfg):
    """Per-level z-score inversion. Returns normalised input unchanged if no stats."""
    cfg = norm_cfg.get("wa", norm_cfg.get("w"))
    if cfg is None:
        return np.asarray(wa, dtype=np.float32)
    wa = np.asarray(wa, dtype=np.float32)
    if isinstance(cfg, list):
        out = wa.copy()
        for z, c in enumerate(cfg):
            out[z] = wa[z] * c["std"] + c["mean"]
        return out
    return wa * cfg["std"] + cfg["mean"]


def load_case_npz(path):
    """Load a compact case exported by tools/export_*.py.

    Expected keys: ku, ku_ka, wa (optional), mask (optional), lat/lon (optional).
    """
    data = np.load(path, allow_pickle=True)
    case = {k: data[k] for k in data.files}
    for key in ("ku", "ku_ka"):
        if key in case:
            case[key] = case[key].astype(np.float32)
    return case


def read_h5_case(h5_path, index):
    """Read one 3D sample from a test.h5 file (keys: ku, ku_ka, wa)."""
    import h5py

    with h5py.File(h5_path, "r") as f:
        case = {
            "ku": f["ku"][index].astype(np.float32),
            "ku_ka": f["ku_ka"][index].astype(np.float32),
            "wa": f["wa"][index].astype(np.float32),
        }
    case["mask"] = case["ku"] > 15.0
    return case
