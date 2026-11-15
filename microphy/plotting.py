"""Small plotting helpers for case figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import LEVELS_M


def _pick_levels(n_levels, wanted_km=(1.5, 4.5, 9.6)):
    levels_km = LEVELS_M[:n_levels] / 1000.0
    return [int(np.argmin(np.abs(levels_km - k))) for k in wanted_km]


def save_case_figure(ku, pred, truth=None, path="case.png", levels=None, pred_lim=(-5, 15)):
    """Rows: Ku reflectivity, predicted wa, (optional) WRF truth wa."""
    levels = _pick_levels(ku.shape[0]) if levels is None else levels
    n_rows = 3 if truth is not None else 2
    fig, axes = plt.subplots(n_rows, len(levels), figsize=(4.2 * len(levels), 3.6 * n_rows), squeeze=False)

    for j, z in enumerate(levels):
        im0 = axes[0, j].imshow(ku[z], origin="lower", cmap="viridis", vmin=15, vmax=50)
        axes[0, j].set_title(f"Ku {LEVELS_M[z] / 1000:.1f} km")
        plt.colorbar(im0, ax=axes[0, j], fraction=0.046, pad=0.03)

        im1 = axes[1, j].imshow(pred[z], origin="lower", cmap="RdBu_r", vmin=pred_lim[0], vmax=pred_lim[1])
        axes[1, j].set_title(f"pred wa {LEVELS_M[z] / 1000:.1f} km")
        plt.colorbar(im1, ax=axes[1, j], fraction=0.046, pad=0.03)

        if truth is not None:
            im2 = axes[2, j].imshow(truth[z], origin="lower", cmap="RdBu_r", vmin=pred_lim[0], vmax=pred_lim[1])
            axes[2, j].set_title(f"truth wa {LEVELS_M[z] / 1000:.1f} km")
            plt.colorbar(im2, ax=axes[2, j], fraction=0.046, pad=0.03)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
