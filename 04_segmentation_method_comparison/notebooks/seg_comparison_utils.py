"""Shared setup for the chapter 4 (segmentation method comparison) figure notebooks:
paths, methods, cell types and colours, loading of the SegTraQ-annotated objects, plot style and output helpers.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import dask.array as da

# dask.array.core is not imported as an attribute by some dask versions, but spatialdata expects it
if not hasattr(da, "core"):
    da.core = importlib.import_module("dask.array.core")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spatialdata as sd
import yaml
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

# -----------------------------------------------------------------------------
# Paths (read from the pipeline config, so notebooks and pipeline always agree)
# -----------------------------------------------------------------------------

NOTEBOOK_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = NOTEBOOK_DIR.parent / "pipeline"
REPO_ROOT = NOTEBOOK_DIR.parents[1]
with (PIPELINE_DIR / "config.yaml").open() as handle:
    CONFIG = yaml.safe_load(handle)


def _pipeline_path(path) -> Path:
    path = Path(os.path.expandvars(str(path))).expanduser()
    # normpath instead of resolve(), so that a data/ symlink is kept in the path
    return path if path.is_absolute() else Path(os.path.normpath(PIPELINE_DIR / path))


SAMPLE = CONFIG["sample"]["name"]
# SEGTRAQ_SEGCOMP_RESULTS overrides the results folder, e.g. to test the notebooks on another run.
RESULTS_ROOT = Path(os.environ.get("SEGTRAQ_SEGCOMP_RESULTS", _pipeline_path(CONFIG["paths"]["results_root"])))
FIG_DIR = RESULTS_ROOT.parent / "figures"
SOURCE_DATA_DIR = RESULTS_ROOT.parent / "source_data"   # data behind each panel, one CSV per panel


def repo_relative(path) -> Path:
    """``path`` relative to the repository root, for printing (absolute if it lies outside the repository)."""
    path = Path(os.path.abspath(path))
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path

# -----------------------------------------------------------------------------
# Methods, cell types and colours
# -----------------------------------------------------------------------------

METHODS = ["xenium", "proseg", "segger", "bidcell"]
METHOD_NAME = {"xenium": "Xenium", "proseg": "Proseg", "segger": "Segger", "bidcell": "BIDCell"}
# Xenium and Proseg have the colours of Visium HD and Proseg in Fig. 5; Segger and BIDCell are swatch 4 of Red and Purple
METHOD_COLOUR = {"xenium": "#cca02b", "proseg": "#0072b2", "segger": "#b94945", "bidcell": "#9d5391"}

GREY = {                                    # neutral tones, light -> dark
    "lightest": "#e6e6ec",
    "light":    "#c9ced9",
    "mid":      "#9ba2b3",
    "dark":     "#717b8f",
    "darker":   "#4b566b",
    "darkest":  "#273246",
}

# SegTraQ's transferred_cell_type, grouped by lineage (this order is used in all panels)
CELL_TYPES = [
    "DCIS1", "DCIS2", "tumor", "myoepi",    # epithelial / tumour
    "stromal", "perivas", "endo",           # stroma and vasculature
    "macro", "dendritic", "mast",           # myeloid
    "T", "B",                               # lymphoid
]
# swatches (1 = lightest, 6 = darkest) of the extended reference palette: warm tumour compartment, red myoepithelium,
# blue/teal microenvironment, purple lymphocytes
CELL_TYPE_COLOUR = {
    "DCIS1":     "#f1dd95",                 # Yellow 2
    "DCIS2":     "#e5c965",                 # Yellow 3
    "tumor":     "#aa5621",                 # Orange 5
    "myoepi":    "#cf6f6a",                 # Red 3
    "stromal":   "#a6cae9",                 # Blue 2
    "perivas":   "#3070ad",                 # Blue 4
    "endo":      "#0f2b59",                 # Blue 6
    "macro":     "#4498a1",                 # Teal 4
    "dendritic": "#a3d0d3",                 # Teal 2
    "mast":      "#15384d",                 # Teal 6
    "T":         "#ccabce",                 # Purple 2
    "B":         "#9d5391",                 # Purple 4
    "unlabelled": GREY["light"],            # Grey 2
}
CELL_TYPE_NAME = {"DCIS1": "DCIS 1", "DCIS2": "DCIS 2", "tumor": "tumour", "myoepi": "myoepithelial",
                  "stromal": "stromal", "perivas": "perivascular", "endo": "endothelial", "macro": "macrophage",
                  "dendritic": "dendritic", "mast": "mast", "T": "T cell", "B": "B cell", "unlabelled": "unlabelled"}

MIN_CELLS_PER_TYPE = 20   # per-cell-type medians are omitted below this number of cells

# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------


def segtraq_zarr(method) -> Path:
    return RESULTS_ROOT / method / f"xenium_{SAMPLE}_{method}_segtraq.zarr"


def load(elements=("images", "shapes", "tables")):
    """SpatialData objects (only the given elements; the transcript points are not needed), their tables, and per-cell
    tables (table.obs) with 'cell_type' ('unlabelled' if missing)."""
    sdata = {m: sd.read_zarr(segtraq_zarr(m), selection=tuple(elements)) for m in METHODS}
    tables = {m: sdata[m].tables["table"] for m in METHODS}
    cells = {}
    for m in METHODS:
        obs = tables[m].obs.copy()
        obs["cell_type"] = obs.transferred_cell_type.astype(str).where(obs.transferred_cell_type.notna(), "unlabelled")
        obs["method"] = m
        cells[m] = obs
    return sdata, tables, cells


def per_type_median(cells, column) -> pd.DataFrame:
    """Median of a per-cell metric per method and cell type (long format); NaN below MIN_CELLS_PER_TYPE cells."""
    rows = []
    for m in METHODS:
        stats = cells[m].groupby("cell_type")[column].agg(["median", "count"]).reindex(CELL_TYPES)
        for ct, (median, count) in stats.iterrows():
            count = 0 if np.isnan(count) else int(count)
            rows.append({"method": METHOD_NAME[m], "cell_type": ct, "cells": count,
                         "median": median if count >= MIN_CELLS_PER_TYPE else np.nan})
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Plot style
# -----------------------------------------------------------------------------

FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]   # first available font is used
FONT_LABEL = 7                                         # axis labels, titles, legend titles
FONT_TICK = 6                                          # tick labels, legends, annotations
RASTER_DPI = 300                                       # resolution of the PNGs and of rasterised content in the SVGs


def setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT_FAMILY,
        "font.size": FONT_LABEL, "axes.labelsize": FONT_LABEL, "axes.titlesize": FONT_LABEL,
        "xtick.labelsize": FONT_TICK, "ytick.labelsize": FONT_TICK, "legend.fontsize": FONT_TICK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.titlelocation": "left", "axes.titlepad": 3,
        "svg.fonttype": "none",                        # keep text editable in the SVG
        "savefig.dpi": RASTER_DPI, "pdf.fonttype": 42,
    })


def add_axes_inches(fig, left, bottom, width, height):
    """Axes at a position given in inches from the lower-left corner of the figure."""
    fig_width, fig_height = fig.get_size_inches()
    return fig.add_axes([left / fig_width, bottom / fig_height, width / fig_width, height / fig_height])


def add_axes_margins(fig, left, bottom, right, top):
    """Axes filling the figure except for the given margins (inches)."""
    fig_width, fig_height = fig.get_size_inches()
    return add_axes_inches(fig, left, bottom, fig_width - left - right, fig_height - bottom - top)


def add_axes_grid(fig, n_rows, n_cols, margins, col_gap=0.0, row_gap=0.0):
    """Grid of equally sized axes inside the margins (inches); returned row by row, top row first."""
    fig_width, fig_height = fig.get_size_inches()
    width = (fig_width - margins["left"] - margins["right"] - (n_cols - 1) * col_gap) / n_cols
    height = (fig_height - margins["bottom"] - margins["top"] - (n_rows - 1) * row_gap) / n_rows
    return [add_axes_inches(fig, margins["left"] + j * (width + col_gap),
                            fig_height - margins["top"] - (i + 1) * height - i * row_gap, width, height)
            for i in range(n_rows) for j in range(n_cols)]


def text_colour_on(colour):
    """Black or white, whichever is more legible on the given background colour."""
    r, g, b = to_rgb(colour)
    return "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white"


def method_handles(line=False, markersize=4):
    """Legend handles for the methods: dots, or dots on a line."""
    return [Line2D([], [], color=METHOD_COLOUR[m], marker="o", ms=markersize, mew=0, lw=1.0 if line else 0,
                   ls="-" if line else "none", label=METHOD_NAME[m]) for m in METHODS]


# -----------------------------------------------------------------------------
# Output
# -----------------------------------------------------------------------------


def save_panel(fig, name) -> Path:
    """Save FIG_DIR/<name>.png and .svg (transparent background) at exactly the figure size (no tight bounding box),
    close the figure and return the PNG path."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", facecolor="white")
    fig.savefig(FIG_DIR / f"{name}.svg", transparent=True)
    plt.close(fig)
    print(f"Saved {repo_relative(FIG_DIR / name)}.png/.svg")
    return FIG_DIR / f"{name}.png"


def save_source_data(table, name) -> pd.DataFrame:
    """Save the data behind one panel as SOURCE_DATA_DIR/<name>.csv."""
    SOURCE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(SOURCE_DATA_DIR / f"{name}.csv", index=False)
    return table
