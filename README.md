# Microphysics-aware 3D retrieval of vertical velocity from spaceborne dual-frequency radar

Reference code and released weights for retrieving the three-dimensional vertical
velocity field `wa` of typhoons from spaceborne dual-frequency radar observations.

The retrieval uses two channels:

| channel | variable | unit | normalisation |
|---|---|---|---|
| 1 | Ku-band reflectivity `Z_Ku` | dBZ | min-max [15, 50] -> [-1, 1] |
| 2 | Ku-Ka differential reflectivity `DFR = Z_Ku - Z_Ka` | dB | min-max [-2, 12] -> [-1, 1] |

and predicts `wa` on 27 fixed height levels (150 m to 12.6 km) over the full
horizontal grid. Two model families are released:

| name | type | checkpoint | size |
|---|---|---|---|
| `auconv3d_morrison_ep50` | deterministic 3D attention U-Net | `weights/unet_auconv3d_morrison_ep50.pth` | 109 MB |
| `ddim3d_ep747` | conditional 3D DDIM (generative, 50 steps) | `weights/ddim3d_ep747.pth` | 352 MB |

Both were trained on WRF typhoon simulations with the Morrison microphysics
scheme, radiated through an offline dual-frequency radar simulator.

## Installation

```bash
git clone https://github.com/kaikaikaili/gpm_w.git
cd gpm_w
pip install -r requirements.txt
```

## Release assets

The two checkpoints are attached to the GitHub Release; checksums and sizes are
in `assets/MANIFEST.md`. Put them at:

```
weights/unet_auconv3d_morrison_ep50.pth
weights/ddim3d_ep747.pth
```

`scripts/download_assets.py` reads `assets/assets.json`, which points at the
`v1.0.0` release, and verifies SHA256 on download:

```bash
python scripts/download_assets.py                 # both checkpoints
python scripts/download_assets.py --only ddim3d_ep747
```

The repository is currently private, so anonymous download URLs return 404. Set
`GITHUB_TOKEN` to a token with read access and the script falls back to the
release asset API:

```bash
GITHUB_TOKEN=<token> python scripts/download_assets.py
```

Everything else is committed: the example cases in `examples/` and the training
normalisation file in `configs/norm_cfg.json` (27 per-level `wa` mean/std,
needed to convert predictions back to m/s).

## Quick start

U-Net on one compact case:

```bash
python scripts/predict_unet.py \
    --case examples/sim/Lekima2019.npz \
    --ckpt weights/unet_auconv3d_morrison_ep50.pth \
    --norm-cfg configs/norm_cfg.json \
    --out outputs/unet.npz --figure outputs/unet.png
```

DDIM (stochastic, `--seed` and `--steps` control the sample):

```bash
python scripts/predict_ddim.py \
    --case examples/sim/Lekima2019.npz \
    --ckpt weights/ddim3d_ep747.pth \
    --norm-cfg configs/norm_cfg.json \
    --steps 50 --seed 0 \
    --out outputs/ddim.npz --figure outputs/ddim.png
```

Both scripts also accept `--h5 <dataset>.h5 --index <n>` for samples stored in
the original HDF5 datasets (`ku`, `ku_ka`, `wa` of shape `(B, 27, H, W)`).
`scripts/plot_case.py --npz outputs/unet.npz` redraws the figure from a saved
prediction.

## Example cases

| file | source | content |
|---|---|---|
| `examples/sim/Lekima2019.npz` | test split, 2019-08-08 05:00 UTC, 199x199 | Ku, Ku-Ka, WRF `wa`, mask |
| `examples/sim/Muifa2022.npz` | test split, 2022-09-12 19:10 UTC, 199x199 | same |
| `examples/sim/Mangkhut2018.npz` | valid split, 2018-09-13 21:40 UTC, 49x49 patch | same |
| `examples/sim/Yagi2024.npz` | valid split, 2024-09-05 15:10 UTC, 49x49 patch | same |
| `examples/gpm/Muifa2022.npz` | GPM DPR 2A-DPR, 2022-09-14 19:25 UTC | DFR, Dm, Nw, vertical velocity, region, lat/lon |
| `examples/gpm/Muifa2022_results.npz` | statistics of the U-Net retrieval for the same overpass | region/overall w profiles, CFADs, conditional averages |
| `examples/gpm/Koinu2023.npz` | GPM DPR 2A-DPR, 2023-10-02 03:44 UTC | same fields |
| `examples/gpm/Koinu2023_results.npz` | statistics of the U-Net retrieval for the same overpass | region/overall w profiles, CFADs, conditional averages |

The simulation cases ship with `ku`, `ku_ka`, `wa` (raw physical units) and
`mask`, i.e. they can be fed to both models directly. GPM cases ship the
pre-processed swath products used for the paper figures; to rebuild
inference-ready GPM inputs run

```bash
python tools/export_gpm_cases.py --case Muifa2022
```

on a machine with the JAXA `gpm` package and 2A-DPR access.

## Rebuilding the simulation examples

The HDF5 datasets are not redistributed. On the cluster:

```bash
python tools/export_sim_cases.py --h5 /work/likai/dsts_27/test.h5 \
    --indices 0,17 --name Lekima2019 --out-dir examples/sim
python tools/export_sim_cases.py --h5 /work/likai/dsts_27/test_Mor.h5 \
    --indices 0,17 --name Lekima2019_Mor --out-dir examples/sim
```

Use `--list` to inspect the number of samples. Re-run
`tools/make_norm_cfg.py` only if the original `norm_cfg.json` is lost.

## Repository layout

```
configs/            model and normalisation configs
microphy/           model definitions, data and plotting helpers
scripts/            inference, plotting and asset download
tools/              dataset / GPM case exporters, normalisation builder
examples/           compact case files (downloaded from the release)
assets/             asset manifest and checksums
```

## Notes and limitations

- Horizontal inputs are expected on the 199 x 199 grid used in training; other
  sizes are accepted by the U-Net, while the DDIM pads to a multiple of 16 and
  crops back.
- Predictions are only meaningful where Ku reflectivity is present; the models
  were trained with a `Z_Ku > 15 dBZ` mask.
- The DDIM is stochastic: different seeds give an ensemble spread that can be
  used as an uncertainty proxy.
- The training data (WRF simulations + radar simulator output) is not part of
  this repository.

## License

MIT, see `LICENSE`. Please also cite the associated paper when using the
weights or code.
