# Release assets

Only the two checkpoints are distributed through the GitHub Release. Example
cases and `configs/norm_cfg.json` are committed to this repository.

## Weights (GitHub Release)

| repo path | staged file | size (bytes) | sha256 |
|---|---|---|---|
| `weights/unet_auconv3d_morrison_ep50.pth` | `../open_source_assets/weights/unet_auconv3d_morrison_ep50.pth` | 114304512 | `cda997c2ee0120451a257c17348d47cf959048959b136d477504ba18de1e2833` |
| `weights/ddim3d_ep747.pth` | `../open_source_assets/weights/ddim3d_ep747.pth` | 368615866 | `f15aed80315482c7165a22e06b11422eeb733bfb377b9e87b22be9ed29f3dfd1` |

Original locations in this workspace:

```
model/model_script/lsf/unet_intrinsic/use_Mor/linear/auconv3d_epoch50.pth
test_model/lsf/ddim_radar_3d_ckpt_fixed/model_ep747.pth
```

> Confirmed: the U-Net checkpoint released here is the Morrison in-line
> (`use_Mor/linear`) run at epoch 50. `paper/gpm_w/valid/inference.py` points to
> `.../use_Mor/auconv3d_epoch50.pth` (without `linear/`), i.e. the same model
> family; the Thompson variant is `.../use_Thompson/auconv3d_epoch50.pth`.

## Cases committed to the repository

| repo path | source | date (UTC) | grid |
|---|---|---|---|
| `examples/sim/Lekima2019.npz` | test split | 2019-08-08 05:00 | 199 x 199 |
| `examples/sim/Muifa2022.npz` | test split | 2022-09-12 19:10 | 199 x 199 |
| `examples/sim/Mangkhut2018.npz` | valid split | 2018-09-13 21:40 | 49 x 49 patch |
| `examples/sim/Yagi2024.npz` | valid split | 2024-09-05 15:10 | 49 x 49 patch |
| `examples/gpm/Muifa2022.npz` | GPM DPR 2A-DPR | 2022-09-14 19:25 | swath |
| `examples/gpm/Muifa2022_results.npz` | U-Net retrieval | same overpass | swath |
| `examples/gpm/Koinu2023.npz` | GPM DPR 2A-DPR | 2023-10-02 03:44 | swath |
| `examples/gpm/Koinu2023_results.npz` | U-Net retrieval | same overpass | swath |

Simulation cases were selected as the strongest-updraft volume within a 10-file
window around the middle of each typhoon period, using the per-case npz files
under `/work/likai/dsts_27/{test,valid}/<typhoon>/`. The valid-split source files
are 49 x 49 patches; the patch with the largest mean updraft is kept.

## Checklist

1. `configs/norm_cfg.json` copied from `/work/likai/dsts_27/norm_cfg.json` — done.
2. Example cases exported and committed — done.
3. Upload the two weights to the GitHub Release.
4. Replace `REPLACE_WITH_RELEASE_URL/...` in `assets.json` with the real URLs.
5. Verify the download path: `python scripts/download_assets.py`.

To regenerate a simulation example from the HDF5 file instead of the per-case
npz:

```bash
python tools/export_sim_cases.py --h5 /work/likai/dsts_27/test.h5 \
    --indices 0,17 --name Lekima2019 --out-dir examples/sim
```
