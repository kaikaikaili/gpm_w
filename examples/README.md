# Example cases

Simulation cases in `examples/sim/` and GPM swaths in `examples/gpm/` are
committed to the repository. The model weights are attached to the GitHub
Release and fetched by `scripts/download_assets.py`.

## Simulation cases (`examples/sim/`)

| file | date (UTC) | grid |
|---|---|---|
| `Lekima2019.npz` | 2019-08-08 05:00 | 199 x 199 |
| `Muifa2022.npz` | 2022-09-12 19:10 | 199 x 199 |
| `Mangkhut2018.npz` | 2018-09-13 21:40 | 49 x 49 patch |
| `Yagi2024.npz` | 2024-09-05 15:10 | 49 x 49 patch |

| key | shape | description |
|---|---|---|
| `ku` | (27, H, W) | Ku reflectivity, dBZ |
| `ku_ka` | (27, H, W) | Ku-Ka DFR, dB |
| `wa` | (27, H, W) | WRF vertical velocity truth, m/s |
| `mask` | (27, H, W) | `ku > 15 dBZ` |
| `case`, `time` | scalar | provenance |

Valid-split sources are distributed as 49 x 49 patches; the patch with the
largest mean updraft is kept.

## GPM cases (`examples/gpm/`)

Swath products derived from JAXA GPM DPR 2A-DPR V08 granules.

`Muifa2022.npz` / `Koinu2023.npz`:

| key | shape | description |
|---|---|---|
| `DFR` | (27, C, A) | Ku-Ka DFR, dB |
| `vertVel` | (27, C, A) | DPR vertical velocity, m/s |
| `Dm`, `Nw` | (27, C, A) | mass-weighted diameter and intercept |
| `precipRate` | (27, C, A) | precipitation rate |
| `region` | (C, A) | typhoon region class (eye / eyewall / rainbands) |
| `lat`, `lon` | (C, A) | pixel coordinates |
| `levels` | (27,) | height levels, m |

`*_results.npz` contains the aggregated analysis used in the paper: regional /
overall / convective / stratiform mean-w profiles with spread and sample counts,
CFADs of `vertVel`, `DFR`, `Dm`, `Nw`, ice/water content, conditional averages,
bright-band statistics and radial profiles. It does not store the 3-D `wa`
volume; run `scripts/predict_ddim.py` / `predict_unet.py` on the exported GPM
input for that.

Inference-ready GPM inputs (Ku, Ka, DFR on the 27 levels) are rebuilt with
`tools/export_gpm_cases.py`; they are not redistributed because the raw
granules are subject to JAXA/NASA data terms.
