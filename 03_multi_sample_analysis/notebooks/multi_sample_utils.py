"""Shared paths, loading and style for the chapter 3 (multi-sample CosMx TMA) figure notebooks."""

from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spatialdata as sd

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

NOTEBOOK_DIR = Path(__file__).resolve().parent
REPO_ROOT = NOTEBOOK_DIR.parents[1]
# ``data/`` folder at the repository root (see the main README).
# SEGTRAQ_MULTISAMPLE_DATA overrides it, e.g. to test the notebooks on another run.
DATA_DIR = Path(os.environ.get("SEGTRAQ_MULTISAMPLE_DATA",
                               REPO_ROOT / "data" / "03_multi_sample_analysis"))
ZARR_DIR = DATA_DIR / "segtraq_zarrs"                       # one SegTraQ-annotated zarr per FOV
FOV_BOUNDS_CSV = DATA_DIR / "fov_metadata" / "fov_bounds.csv"  # FOV positions on the TMA
FIG_DIR = DATA_DIR / "figures"


def repo_relative(path) -> Path:
    """``path`` relative to the repository root, for printing (absolute if it lies outside the repository)."""
    path = Path(os.path.abspath(path))
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path

# -----------------------------------------------------------------------------
# Analysis settings shared by the figures
# -----------------------------------------------------------------------------

P_THR = 0.05        # border admixture counts as significant below this p-value
DEPTH_THR = 100     # FOVs with a median below this many transcripts per cell are low-depth

UNS_METRICS = ["num_cells", "num_transcripts", "perc_unassigned_transcripts",
               "connectedness_transferred_cell_type", "silhouette_score_transferred_cell_type",
               "mean_purity_leiden", "mean_ari_leiden"]
OBS_MEDIAN_METRICS = ["transcript_count", "gene_count", "marker_balanced_accuracy", "rctd_contamination"]

# -----------------------------------------------------------------------------
# Colours and style
# -----------------------------------------------------------------------------

C_HIGHLIGHT = "#c93e3f"   # low-depth FOVs, highlighted transcripts
C_BACKGROUND = "#c8ceda"  # other FOVs
C_EDGE = "#243248"        # marker edges, cell outlines
C_GUIDE = "#6f7b91"       # guide lines
C_MODULE = "#49566d"      # heatmap module brackets
CELL_GRAY = "#e6e6ed"     # "Other cell" / "Not evaluated"

RC_PARAMS = {
    "font.family": "sans-serif", "font.size": 5, "axes.labelsize": 6, "axes.titlesize": 6,
    "legend.fontsize": 5, "xtick.labelsize": 5, "ytick.labelsize": 5,
    "axes.linewidth": 0.5, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
    "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "standard",
    "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.labelweight": "normal",
    "lines.linewidth": 1.2, "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none",
}


def setup_style() -> None:
    mpl.rcdefaults()
    mpl.rcParams.update(RC_PARAMS)


def save_figure(fig, name: str, dpi: int = 300, **savefig_kwargs) -> Path:
    """Save ``fig`` as ``FIG_DIR/<name>.png`` and ``.svg``, close it and return the PNG path."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    kwargs = {"bbox_inches": "tight", "pad_inches": 0.02, **savefig_kwargs}
    for suffix in ("png", "svg"):
        fig.savefig(FIG_DIR / f"{name}.{suffix}", dpi=dpi, **kwargs)
    plt.close(fig)
    print(f"Saved {repo_relative(FIG_DIR / name)}.png/.svg")
    return FIG_DIR / f"{name}.png"


def add_panel_letters(fig, axes_and_letters, fontsize=8) -> None:
    """Bold letter at the top-left corner of each axis' tight bounding box (call after drawing)."""
    renderer = fig.canvas.get_renderer()
    for ax, letter in axes_and_letters:
        box = ax.get_tightbbox(renderer)
        fig.text(box.x0 / fig.bbox.width - 0.004, box.y1 / fig.bbox.height, letter, fontsize=fontsize,
                 fontweight="bold", ha="right", va="top")


# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------

def find_zarrs(zarr_dir=ZARR_DIR) -> dict[int, Path]:
    """{fov: path} for every *_<fov>.zarr, sorted by FOV."""
    paths = {}
    for path in Path(zarr_dir).glob("*.zarr"):
        match = re.search(r"_(\d+)\.zarr$", path.name)
        if match:
            paths[int(match.group(1))] = path
    assert paths, f"no *_<fov>.zarr found in {zarr_dir}"
    return dict(sorted(paths.items()))


def uns_scalar(uns, key) -> float:
    return float(np.asarray(uns[key])) if key in uns else np.nan


def significant_border_admixture(obs, p_thr=P_THR) -> float:
    """Mean border-admixture score over cells, counting non-significant (p >= p_thr) or negative scores as 0."""
    p = pd.to_numeric(obs.border_admixture_p_value, errors="coerce")
    score = pd.to_numeric(obs.border_admixture_score, errors="coerce")
    valid = np.isfinite(p) & np.isfinite(score)
    if not valid.any():
        return np.nan
    significant = (p < p_thr) & (score > 0)
    return np.where(significant[valid], score[valid], 0).mean()


def load_fovs(paths=None):
    """Read every FOV.

    Returns
    -------
    metrics : one row of summary metrics per FOV, joined with its TMA position (fov_bounds.csv)
    cells : per-cell transcript counts of all FOVs (columns transcript_count, fov)
    sdata : {fov: SpatialData}
    """
    paths = find_zarrs() if paths is None else paths
    rows, cells, sdata_by_fov, missing = {}, [], {}, set()
    for fov, path in paths.items():
        sdata = sd.read_zarr(path)
        sdata_by_fov[fov] = sdata
        obs, uns = sdata.tables["table"].obs, sdata.tables["table"].uns
        cells.append(obs[["transcript_count"]].assign(fov=fov))
        missing |= {k for k in UNS_METRICS if k not in uns}
        row = {k: uns_scalar(uns, k) for k in UNS_METRICS}
        for col in OBS_MEDIAN_METRICS:
            row[f"{col}_med"] = obs[col].median() if col in obs else np.nan
        row["contamination_strength_mean"] = obs.contamination_strength.mean()
        row["border_admixture_sig_mean"] = significant_border_admixture(obs)
        # permutation-corrected top-bottom similarity (< 0 = less similar than expected); NaN = cell not evaluated
        row["similarity_top_bottom_mean"] = (pd.to_numeric(obs.similarity_top_bottom, errors="coerce").mean()
                                             if "similarity_top_bottom" in obs else np.nan)
        row["dapi"] = obs["Mean.DAPI"].median()
        rows[fov] = row
    if missing:
        print(f"warning: not in table.uns of at least one FOV (set to NaN): {sorted(missing)}")
    metrics = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    tiles = pd.read_csv(FOV_BOUNDS_CSV).set_index("fov")
    metrics = metrics.join(tiles, how="left")
    return metrics, pd.concat(cells, ignore_index=True), sdata_by_fov


def low_depth_fovs(metrics, threshold=DEPTH_THR) -> list[int]:
    """FOVs with a median of fewer than `threshold` transcripts per cell."""
    return sorted(metrics.index[metrics.transcript_count_med < threshold].tolist())
