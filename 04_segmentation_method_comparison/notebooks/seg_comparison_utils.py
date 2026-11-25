"""Shared setup for the chapter 4 (segmentation method comparison) figure notebooks:
paths, methods and colours, loading of the SegTraQ-annotated objects, per-cell-type counts and plot style.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import dask.array as da

# dask.array.core is not imported as an attribute by some dask versions, but spatialdata expects it
da.core = importlib.import_module("dask.array.core")

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import spatialdata as sd
import yaml
from matplotlib.lines import Line2D

# -----------------------------------------------------------------------------
# Paths (read from the pipeline config, so notebooks and pipeline always agree)
# -----------------------------------------------------------------------------

NOTEBOOK_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = NOTEBOOK_DIR.parent / "pipeline"
with (PIPELINE_DIR / "config.yaml").open() as handle:
    CONFIG = yaml.safe_load(handle)


def _pipeline_path(path) -> Path:
    path = Path(os.path.expandvars(str(path))).expanduser()
    return path if path.is_absolute() else (PIPELINE_DIR / path).resolve()


SAMPLE = CONFIG["sample"]["name"]
# SEGTRAQ_SEGCOMP_RESULTS overrides the results folder, e.g. to test the notebooks on another run.
RESULTS_ROOT = Path(os.environ.get("SEGTRAQ_SEGCOMP_RESULTS", _pipeline_path(CONFIG["paths"]["results_root"])))
FIG_DIR = RESULTS_ROOT.parent / "figures"

# -----------------------------------------------------------------------------
# Methods, cell types and colours (Nature palette; the default segmentation is neutral)
# -----------------------------------------------------------------------------

METHODS = ["xenium", "proseg", "segger", "bidcell"]
METHOD_NAME = {"xenium": "Xenium", "proseg": "Proseg", "segger": "Segger", "bidcell": "BIDCell"}
METHOD_COLOUR = {"xenium": "#635F4A", "proseg": "#EB6E23", "segger": "#4CBCBC", "bidcell": "#0E4F90"}

# SegTraQ's transferred_cell_type, at full granularity
CELL_TYPES = ["DCIS1", "DCIS2", "tumor", "myoepi", "stromal", "perivas", "endo", "macro", "dendritic", "mast", "T", "B"]
CELL_TYPE_NAME = {"DCIS1": "DCIS 1", "DCIS2": "DCIS 2", "tumor": "tumour", "myoepi": "myoepithelial",
                  "stromal": "stromal", "perivas": "perivascular", "endo": "endothelial", "macro": "macrophage",
                  "dendritic": "dendritic", "mast": "mast", "T": "T cell", "B": "B cell", "unlabelled": "unlabelled"}
CELL_TYPE_COLOUR = {"DCIS1": "#F7DB88", "DCIS2": "#9BA539", "tumor": "#84341B", "myoepi": "#DF6765",
                    "stromal": "#109AA4", "perivas": "#126879", "endo": "#491B50", "macro": "#1072B2",
                    "dendritic": "#C8C62D", "mast": "#DEBDA2", "T": "#9FCAE9", "B": "#D4AACC", "unlabelled": "#FFFFFF"}

MIN_CELLS_PER_TYPE = 20   # per-cell-type medians are omitted below this number of cells

# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------


def segtraq_zarr(method) -> Path:
    return RESULTS_ROOT / method / f"xenium_{SAMPLE}_{method}_segtraq.zarr"


def load():
    """SpatialData objects, their tables, and per-cell tables with 'cell_type' ('unlabelled' if missing)."""
    sdata = {m: sd.read_zarr(segtraq_zarr(m)) for m in METHODS}
    tables = {m: sdata[m].tables["table"] for m in METHODS}
    cells = {}
    for m in METHODS:
        obs = tables[m].obs.copy()
        obs["cell_type"] = obs.transferred_cell_type.astype(str).where(obs.transferred_cell_type.notna(), "unlabelled")
        obs["method"] = m
        cells[m] = obs
    return sdata, tables, cells


def cell_type_counts(cells) -> pd.DataFrame:
    """Cells per method (rows) and cell type (columns, incl. 'unlabelled')."""
    return (pd.DataFrame({m: cells[m].cell_type.value_counts() for m in METHODS}).T
            .reindex(columns=CELL_TYPES + ["unlabelled"]).fillna(0).astype(int))


def cell_types_by_abundance(n_cells) -> list[str]:
    """Cell types ordered by abundance, pooled over methods."""
    return list(n_cells[CELL_TYPES].sum().sort_values(ascending=False).index)


def per_type_median(cells, column) -> pd.DataFrame:
    """Median of a per-cell metric per method and cell type; NaN below MIN_CELLS_PER_TYPE cells."""
    out = {}
    for m in METHODS:
        g = cells[m].groupby("cell_type")[column].agg(["median", "count"]).reindex(CELL_TYPES)
        out[m] = g["median"].where(g["count"] >= MIN_CELLS_PER_TYPE)
    return pd.DataFrame(out).T


# -----------------------------------------------------------------------------
# Plot style (Nature artwork guide: text >= 7 pt, 180 mm figure width)
# -----------------------------------------------------------------------------

MM = 1 / 25.4      # inches per mm
POINT_ALPHA = 0.7  # transparency of per-cell-type points, so overlapping points stay visible
RC_PARAMS = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.titlelocation": "left", "axes.titlepad": 4, "pdf.fonttype": 42, "svg.fonttype": "none",
    "savefig.dpi": 300,
}


def setup_style() -> None:
    mpl.rcParams.update(RC_PARAMS)


def method_legend_handles(markersize=4):
    return [Line2D([], [], marker="o", ls="none", color=METHOD_COLOUR[m], ms=markersize, label=METHOD_NAME[m])
            for m in METHODS]


def add_panel_letters(fig, axes_and_letters):
    """Bold panel letters at the top-left corner of each axis (including its tick labels)."""
    renderer = fig.canvas.get_renderer()
    for ax, letter in axes_and_letters:
        box = ax.get_tightbbox(renderer)
        fig.text(box.x0 / fig.bbox.width - 0.004, box.y1 / fig.bbox.height, letter,
                 fontsize=8, fontweight="bold", ha="right", va="top")


def save_figure(fig, name, dpi=300) -> Path:
    """Save as FIG_DIR/<name>.png and .svg, close the figure and return the PNG path."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(FIG_DIR / f"{name}.{suffix}", dpi=dpi)
    plt.close(fig)
    print(f"Saved {FIG_DIR / name}.png/.svg")
    return FIG_DIR / f"{name}.png"
