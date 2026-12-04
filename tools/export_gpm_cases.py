#!/usr/bin/env python3
"""Export compact GPM DPR cases (Ku, Ka, DFR, lat/lon) for the released examples.

Requires the JAXA `gpm` package and access to 2A-DPR granules (PPS).  The
pre-processing mirrors paper/gpm_w/gpm_ty/gpm_typhoon_unet_inference.py.

    python tools/export_gpm_cases.py --case Muifa2022
    python tools/export_gpm_cases.py --case Koinu2023
    python tools/export_gpm_cases.py --start 2022-09-14T19:25:00 --end 2022-09-14T19:30:00 \
        --name Muifa2022 --bbox 22 30 120 128 --out examples/gpm/Muifa2022.npz
"""

import argparse
import os
import sys
import traceback

import numpy as np
from scipy.interpolate import interp1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from microphy.data import LEVELS_M

CASES = {
    "Muifa2022": {
        "start": "2022-09-14T19:25:00",
        "end": "2022-09-14T19:30:00",
        "bbox": (22.0, 30.0, 120.0, 128.0),
    },
    "Koinu2023": {
        "start": "2023-10-02T03:44:00",
        "end": "2023-10-02T03:50:00",
        "bbox": (18.0, 26.0, 122.0, 130.0),
    },
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=sorted(CASES), help="pre-defined case")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--name", default="gpm_case")
    p.add_argument("--version", type=int, default=8)
    p.add_argument("--bbox", type=float, nargs=4, metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"))
    p.add_argument("--out", default=None)
    return p.parse_args()


def load_granule(start_time, end_time, version):
    import gpm

    return gpm.open_dataset(
        product="2A-DPR",
        start_time=start_time,
        end_time=end_time,
        product_type="RS",
        version=version,
        chunks=None,
    )


def extract_ku_ka(ds):
    z_factor = ds["zFactorFinal"].values
    freqs = ds["radar_frequency"].values
    z_ku = z_factor[..., np.where(freqs == "Ku")[0][0]]
    z_ka = z_factor[..., np.where(freqs == "Ka")[0][0]]
    height = ds["height"].values
    lat, lon = ds["lat"].values, ds["lon"].values
    if lat.ndim == 1 and lon.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)
    return z_ku, z_ka, height, lat, lon


def interp_to_levels(z_ku, z_ka, height_raw, levels=LEVELS_M):
    """Linear interpolation to fixed heights; columns with <3 valid bins are zero."""
    data_ku = np.transpose(z_ku, (2, 0, 1))
    data_ka = np.transpose(z_ka, (2, 0, 1))
    height = np.transpose(height_raw, (2, 0, 1))

    n_levels, n_cross, n_along = len(levels), data_ku.shape[1], data_ku.shape[2]
    out_ku = np.zeros((n_levels, n_cross, n_along), dtype=np.float32)
    out_ka = np.zeros_like(out_ku)
    for c in range(n_cross):
        for a in range(n_along):
            h_col, ku_col, ka_col = height[:, c, a], data_ku[:, c, a], data_ka[:, c, a]
            valid = (h_col > 0) & np.isfinite(ku_col) & np.isfinite(ka_col)
            if valid.sum() > 2:
                order = np.argsort(h_col[valid])
                out_ku[:, c, a] = interp1d(
                    h_col[valid][order], ku_col[valid][order], bounds_error=False, fill_value=0
                )(levels)
                out_ka[:, c, a] = interp1d(
                    h_col[valid][order], ka_col[valid][order], bounds_error=False, fill_value=0
                )(levels)

    dwr = out_ku - out_ka
    low = out_ku < 10.0
    out_ku[low] = 0.0
    out_ka[low] = 0.0
    dwr[low] = 0.0
    return out_ku, out_ka, dwr


def main():
    args = parse_args()
    start, end, bbox, name = args.start, args.end, args.bbox, args.name
    if args.case:
        c = CASES[args.case]
        start, end = c["start"], c["end"]
        bbox = bbox or c["bbox"]
        name = args.case
    if not (start and end):
        raise SystemExit("provide --case or --start/--end")

    ds = load_granule(start, end, args.version)
    try:
        z_ku, z_ka, height, lat, lon = extract_ku_ka(ds)
    finally:
        try:
            ds.close()
        except Exception:
            pass

    try:
        ku, ka, dwr = interp_to_levels(z_ku, z_ka, height)
    except Exception:
        traceback.print_exc()
        raise

    if bbox is not None:
        lat_min, lat_max, lon_min, lon_max = bbox
        rows, cols = np.where((lat >= lat_min) & (lat <= lat_max) & (lon >= lon_min) & (lon <= lon_max))
        if rows.size == 0:
            raise SystemExit("no pixels inside the requested bbox")
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        ku, ka, dwr = ku[:, r0:r1, c0:c1], ka[:, r0:r1, c0:c1], dwr[:, r0:r1, c0:c1]
        lat, lon = lat[r0:r1, c0:c1], lon[r0:r1, c0:c1]
        print(f"cropped to cross={r1 - r0}, along={c1 - c0}")

    out = args.out or os.path.join("examples", "gpm", f"{name}.npz")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(
        out,
        ku=ku.astype(np.float32),
        ku_ka=dwr.astype(np.float32),
        ka=ka.astype(np.float32),
        lat=lat.astype(np.float32),
        lon=lon.astype(np.float32),
        levels=LEVELS_M,
        case=name,
        start=start,
        end=end,
    )
    print(f"saved {out}  ku={ku.shape}")


if __name__ == "__main__":
    main()
