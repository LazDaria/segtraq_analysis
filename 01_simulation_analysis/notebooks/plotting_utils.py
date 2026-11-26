"""Shared paths, loaders, styling and plotting helpers for the chapter 1 figures.

Every figure notebook in this folder imports from here, so palettes, metric
definitions and the metric-matrix ("bubble") plot are defined only once.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spatialdata as sd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle
from sklearn.mixture import GaussianMixture

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

NOTEBOOK_DIR = Path(__file__).resolve().parent
REPO_ROOT = NOTEBOOK_DIR.parents[1]
# ``data/`` folder at the repository root (see the main README).
# SEGTRAQ_SIM_DATA overrides it, e.g. to test the notebooks on another run.
DATA_DIR = Path(
    os.environ.get(
        "SEGTRAQ_SIM_DATA",
        REPO_ROOT / "data" / "01_simulation_analysis",
    )
)
FIG_DIR = DATA_DIR / "figures"
RC_FILE = NOTEBOOK_DIR / "pub_matplotlib_rc.ini"


def repo_relative(path) -> Path:
    """``path`` relative to the repository root, for printing (absolute if it lies outside the repository)."""
    path = Path(os.path.abspath(path))
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path

# -----------------------------------------------------------------------------
# SpatialData keys (as written by ../scripts/*_sweep.py)
# -----------------------------------------------------------------------------

CELLS_KEY = "cells"
NUCLEI_KEY = "nuclei"
POINTS_KEY = "transcripts"
TABLE_KEY = "counts"
TABLE_CELL_ID_KEY = "instance_id"
CELLTYPE_KEY = "celltype"

# -----------------------------------------------------------------------------
# Sweep design (must match the scripts)
# -----------------------------------------------------------------------------

FRACTIONS = (0.2, 0.4, 0.6, 0.8)
PERTURBATIONS = ("undersegmented_1", "undersegmented_2", "oversegmented")
LEAKAGE_VALUES = (0.0, 0.2, 0.4, 0.6)
MIXING_VALUES = (0.0, 0.1, 0.2, 0.3, 0.4)

MORPHOLOGY_EXPERIMENTS = ["baseline"] + [
    f"{perturbation}_f{fraction:.1f}"
    for perturbation in PERTURBATIONS
    for fraction in FRACTIONS
]

# -----------------------------------------------------------------------------
# Style
# -----------------------------------------------------------------------------

TITLE_FONTSIZE = 7
FONTSIZE = 5
P_VALUE_THRESHOLD = 0.05

CELLTYPE_ORDER = (
    "round_small",
    "round_medium",
    "round_large",
    "elongated_short",
    "elongated_long",
)
CELLTYPE_PALETTE = {
    "round_small": "#c8e7fb",  # blue (1)
    "round_medium": "#5799d1",  # blue (3)
    "round_large": "#064e91",  # blue (5)
    "elongated_short": "#f6dc8a",  # yellow (2)
    "elongated_long": "#cba02c",  # yellow (4)
}
CELLTYPE_LABELS = {
    "round_small": "Round small",
    "round_medium": "Round medium",
    "round_large": "Round large",
    "elongated_short": "Elongated short",
    "elongated_long": "Elongated long",
}
PERTURBED_COLOR = "#c93e40"  # red (4)
NUCLEUS_GRAY = "#c7ceda"  # light gray (2)
HIGHLIGHT_RED = "red"
HIGHLIGHT_RED_LEGEND = "#c93e40"  # red (4)
CELL_OUTLINE_COLOR = "#6e7b91"  # gray (4)


def setup_style() -> None:
    """Apply the publication rc file and keep SVG text editable."""
    mpl.rcdefaults()
    mpl.rc_file(RC_FILE)
    plt.style.use(RC_FILE)
    plt.rcParams["svg.fonttype"] = "none"


def save_figure(fig, name: str, dpi: int = 300) -> Path:
    """Save ``fig`` as ``FIG_DIR/<name>.png`` and ``.svg``, close it and return the PNG path."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(FIG_DIR / f"{name}.{suffix}", dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {repo_relative(FIG_DIR / name)}.png/.svg")
    return FIG_DIR / f"{name}.png"


def add_panel_letters(fig, axes_and_letters) -> None:
    """Bold panel letter at the top-left corner of each axis' tight bounding box.

    Call after the figure is laid out (``fig.canvas.draw()``).
    """
    renderer = fig.canvas.get_renderer()
    for ax, letter in axes_and_letters:
        box = ax.get_tightbbox(renderer)
        fig.text(
            box.x0 / fig.bbox.width - 0.004, box.y1 / fig.bbox.height, letter,
            fontsize=8, fontweight="bold", ha="right", va="top",
        )


# -----------------------------------------------------------------------------
# Loaders
# -----------------------------------------------------------------------------

def load_morphology() -> dict[str, sd.SpatialData]:
    directory = DATA_DIR / "morphology"
    return {name: sd.read_zarr(directory / f"{name}.zarr") for name in MORPHOLOGY_EXPERIMENTS}


def load_leakage() -> dict[float, sd.SpatialData]:
    directory = DATA_DIR / "leakage"
    return {
        leakage: sd.read_zarr(directory / f"sdata_leakage_{leakage:.1f}.zarr")
        for leakage in LEAKAGE_VALUES
    }


def load_mixing() -> dict[float, sd.SpatialData]:
    directory = DATA_DIR / "mixing"
    return {
        mixing: sd.read_zarr(directory / f"mixing_{mixing:.1f}.zarr")
        for mixing in MIXING_VALUES
    }


# -----------------------------------------------------------------------------
# Metric summaries (one row per condition)
# -----------------------------------------------------------------------------

OBS_METRICS = [
    "transcript_count",
    "gene_count",
    "cell_area",
    "elongation",
    "circularity",
    "iou",
    "nucleus_fraction",
    "similarity_nucleus_cell",
    "similarity_nucleus_cytoplasm",
    "border_admixture_score",
    "rctd_contamination",
    "marker_balanced_accuracy",
    "contamination_strength",
    "distance_to_cell_membrane_norm_all_genes",
    "distance_to_cell_centroid_norm_all_genes",
    "perc_nucleus_all_genes",
    "perc_cytoplasm_all_genes",
    "perc_outside_cell_all_genes",
    "skew_dist_to_cell_membrane_all_genes",
]

UNS_METRICS = [
    "perc_unassigned_transcripts",
    "silhouette_score_transferred_cell_type",
    "mean_purity_leiden",
    "connectedness_transferred_cell_type",
    "mean_ari_leiden",
]

SIGNIFICANCE_PAIRS = {
    "similarity_nucleus_cell": "similarity_nucleus_cell_p_value",
    "similarity_nucleus_cytoplasm": "similarity_nucleus_cytoplasm_p_value",
    "border_admixture_score": "border_admixture_p_value",
}

# Rows of the metric matrices, grouped by SegTraQ module.
METRIC_INFO_BY_MODULE = {
    "Baseline": {
        "perc_unassigned_transcripts": "% unassigned",
        "num_cells": "Number of cells",
        "mean_transcript_count": "Transcripts per cell",
        "mean_gene_count": "Genes per cell",
        "mean_cell_area": "Cell area",
        "mean_elongation": "Elongation",
        "mean_circularity": "Circularity",
    },
    "Region similarity": {
        "mean_iou": "Nucleus-cell IoU",
        "mean_nucleus_fraction": "Nucleus fraction",
        "mean_similarity_nucleus_cell": "Nucleus-cell similarity residual",
        "perc_significant_similarity_nucleus_cell": "% sign. nucleus-cell similarity",
        "mean_similarity_nucleus_cytoplasm": "Nucleus-cytoplasm similarity residual",
        "perc_significant_similarity_nucleus_cytoplasm": "% sign. nucleus-cytoplasm similarity",
        "mean_border_admixture_score": "Border admixture residual",
        "perc_significant_border_admixture_score": "% sign. border admixture",
    },
    "Supervised": {
        "mean_marker_balanced_accuracy": "Marker balanced accuracy",
        "mean_contamination_strength": "Contamination strength",
        "mean_rctd_contamination": "RCTD contamination",
        "mean_mecr_odds_ratio": "Mean MECR odds ratio",
        "mean_mecr_coexpression_fraction": "Mean coexpression fraction",
        "perc_significant_coexpressed": "% sign. co-expressed marker-pairs",
    },
    "Clustering stability": {
        "silhouette_score_transferred_cell_type": "Silhouette score",
        "mean_purity_leiden": "Mean purity",
        "connectedness_transferred_cell_type": "Cluster connectedness",
        "mean_ari_leiden": "Mean ARI",
    },
    "Point statistics": {
        "mean_distance_to_cell_membrane_norm_all_genes": "Distance to membrane",
        "mean_distance_to_cell_centroid_norm_all_genes": "Distance to centroid",
        "mean_perc_nucleus_all_genes": "% in nucleus",
        "mean_perc_cytoplasm_all_genes": "% in cytoplasm",
        "mean_perc_outside_cell_all_genes": "% outside cell",
        "mean_skew_dist_to_cell_membrane_all_genes": "Distance skewness",
    },
}

PERCENTAGE_METRICS = {
    "perc_unassigned_transcripts",
    "perc_significant_similarity_nucleus_cell",
    "perc_significant_similarity_nucleus_cytoplasm",
    "perc_significant_border_admixture_score",
    "perc_significant_coexpressed",
}


def _perc_significant(pvalues: pd.Series) -> float:
    pvalues = pd.to_numeric(pvalues, errors="coerce")
    evaluable = pvalues.notna() & np.isfinite(pvalues)
    if not evaluable.any():
        return np.nan
    return 100 * (pvalues.loc[evaluable] < P_VALUE_THRESHOLD).mean()


def _finite_mean(values) -> float:
    values = pd.to_numeric(values, errors="coerce")
    values = values[np.isfinite(values)]
    return values.mean() if not values.empty else np.nan


def summarize_metrics(sdata_by_condition: dict) -> pd.DataFrame:
    """Summarize per-cell and sample-level SegTraQ results per condition.

    Per-cell metrics are means over evaluable cells; for the null-corrected
    region-similarity metrics, the percentage of cells with p < 0.05 is added.
    MECR is summarized as the mean finite odds ratio, the mean co-expression
    fraction and the percentage of pairs with adjusted p < 0.05.
    """
    rows = {}
    for condition, sdata in sdata_by_condition.items():
        table = sdata.tables[TABLE_KEY]
        obs, uns = table.obs, table.uns
        row = {"num_cells": uns.get("num_cells", table.n_obs)}

        for metric in OBS_METRICS:
            row[f"mean_{metric}"] = (
                pd.to_numeric(obs[metric], errors="coerce").mean() if metric in obs else np.nan
            )
        for metric, pvalue_col in SIGNIFICANCE_PAIRS.items():
            row[f"perc_significant_{metric}"] = (
                _perc_significant(obs[pvalue_col]) if pvalue_col in obs else np.nan
            )
        for metric in UNS_METRICS:
            value = uns.get(metric, np.nan)
            row[metric] = value if np.isscalar(value) else np.nan

        mecr = uns.get("mutually_exclusive_coexpression_rate")
        if isinstance(mecr, pd.DataFrame):
            row["mean_mecr_odds_ratio"] = _finite_mean(mecr.get("odds_ratio"))
            row["mean_mecr_coexpression_fraction"] = _finite_mean(mecr.get("coexpression_fraction"))
            row["perc_significant_coexpressed"] = _perc_significant(mecr.get("pvalue_adj"))
        else:
            row["mean_mecr_odds_ratio"] = np.nan
            row["mean_mecr_coexpression_fraction"] = np.nan
            row["perc_significant_coexpressed"] = np.nan

        rows[condition] = row
    return pd.DataFrame.from_dict(rows, orient="index")


# -----------------------------------------------------------------------------
# Metric matrix (bubble) plot
# -----------------------------------------------------------------------------

def _format_value(metric: str, value: float, percentage_decimals: int) -> str:
    if not np.isfinite(value):
        return "NA"
    if metric == "num_cells":
        return f"{value:,.0f}"
    if metric in PERCENTAGE_METRICS:
        return f"{value:.{percentage_decimals}f}"
    if abs(value) >= 100:
        return f"{value:.0f}"
    rounded = round(value, 2)
    return f"{0.0 if rounded == 0 else rounded:.2f}"


def plot_metric_matrix(
    ax,
    metrics_df: pd.DataFrame,
    module_dict: dict[str, dict[str, str]],
    conditions: list,
    condition_labels: list[str],
    xlabel: str = "",
    rotate_xticklabels: bool = False,
    module_label_offset: float = -0.85,
    group_boundaries: tuple[float, ...] = (),
    percentage_decimals: int = 1,
    min_size: float = 200,
    max_size: float = 320,
) -> None:
    """One row per metric, one column per condition.

    Bubble size and colour are min-max scaled within each metric (after
    rounding to the displayed precision); the printed number is the value.
    """
    metric_info = {m: label for metrics in module_dict.values() for m, label in metrics.items()}
    metrics = list(metric_info)
    y_positions = np.arange(len(metrics))
    x_positions = np.arange(len(conditions))

    module_ranges, module_boundaries, start = {}, [], 0
    for module, module_metrics in module_dict.items():
        end = start + len(module_metrics) - 1
        module_ranges[module] = (y_positions[start], y_positions[end])
        start += len(module_metrics)
        if start < len(metrics):
            module_boundaries.append(start - 0.5)

    for y, metric in zip(y_positions, metrics):
        if metric in metrics_df.columns:
            values = metrics_df.reindex(conditions)[metric].astype(float).to_numpy()
        else:
            values = np.full(len(conditions), np.nan)
        finite = np.isfinite(values)
        text_colors = np.full(len(values), "black", dtype=object)

        if finite.any():
            # Scale on the displayed precision, so equal labels get equal bubbles.
            size_values = values.copy()
            if metric == "num_cells" or np.any(np.abs(values[finite]) >= 100):
                decimals = 0
            elif metric in PERCENTAGE_METRICS:
                decimals = percentage_decimals
            else:
                decimals = 2
            size_values[finite] = np.round(size_values[finite], decimals) + 0.0
            vmin, vmax = np.nanmin(size_values[finite]), np.nanmax(size_values[finite])
            normalized = (
                np.full_like(size_values, 0.5)
                if vmin == vmax
                else (size_values - vmin) / (vmax - vmin)
            )
            ax.scatter(
                x_positions[finite],
                np.repeat(y, finite.sum()),
                s=(min_size + normalized * (max_size - min_size))[finite],
                c=size_values[finite],
                cmap="viridis",
                norm=Normalize(vmin=vmin, vmax=vmax),
                edgecolor="black",
                linewidth=0.4,
            )
            # Black text on light fills, white on dark ones.
            rgba = plt.cm.viridis(normalized[finite])
            luminance = 0.299 * rgba[:, 0] + 0.587 * rgba[:, 1] + 0.114 * rgba[:, 2]
            text_colors[finite] = np.where(luminance > 0.5, "black", "white")

        for x, value in enumerate(values):
            ax.text(
                x, y, _format_value(metric, value, percentage_decimals),
                ha="center", va="center", fontsize=FONTSIZE, color=text_colors[x],
            )

    if rotate_xticklabels:
        ax.set_xticks(x_positions, labels=condition_labels, rotation=45, ha="right")
    else:
        ax.set_xticks(x_positions, labels=condition_labels)
    ax.set_yticks(y_positions, labels=list(metric_info.values()))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    ax.tick_params(axis="both", labelsize=FONTSIZE, width=0.5, length=2, pad=2)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

    for boundary in module_boundaries:
        ax.axhline(boundary, color="lightgrey", linewidth=0.5, zorder=0)
    for boundary in group_boundaries:
        ax.axvline(boundary, color="lightgrey", linewidth=0.5, zorder=0)

    for module, (start_y, end_y) in module_ranges.items():
        ax.text(
            module_label_offset, (start_y + end_y) / 2, module,
            transform=ax.get_yaxis_transform(), ha="center", va="center", rotation=90,
            fontweight="bold", fontsize=TITLE_FONTSIZE, clip_on=False,
        )

    ax.set_xlim(-0.5, len(conditions) - 0.5)
    ax.set_ylim(len(metrics) - 0.5, -0.5)


# -----------------------------------------------------------------------------
# Spatial-panel helpers
# -----------------------------------------------------------------------------

def round_limits_outward(vmin: float, vmax: float, decimals: int = 1) -> tuple[float, float]:
    """Round vmin down and vmax up to ``decimals`` digits (range only grows).

    Negative ``decimals`` rounds to tens, hundreds, ...
    """
    factor = 10**decimals
    eps = 1e-9
    vmin_r = math.floor(vmin * factor + eps) / factor
    vmax_r = math.ceil(vmax * factor - eps) / factor
    return round(vmin_r, decimals), round(vmax_r, decimals)


def centered_cmap(cmap_name: str, vmin: float, vcenter: float, vmax: float, n: int = 256):
    """``cmap_name`` with its centre colour at ``vcenter`` for a linear Normalize.

    Unlike TwoSlopeNorm, this keeps the colourbar axis linear in the data when
    [vmin, vmax] is not symmetric around ``vcenter``.
    """
    base_cmap = plt.get_cmap(cmap_name)
    midpoint = (vcenter - vmin) / (vmax - vmin)
    reg_index = np.linspace(0, 1, n + 1)
    shifted_index = np.hstack([
        np.linspace(0.0, midpoint, n // 2, endpoint=False),
        np.linspace(midpoint, 1.0, n // 2 + 1, endpoint=True),
    ])
    cdict = {"red": [], "green": [], "blue": [], "alpha": []}
    for ri, si in zip(reg_index, shifted_index):
        r, g, b, a = base_cmap(ri)
        cdict["red"].append((si, r, r))
        cdict["green"].append((si, g, g))
        cdict["blue"].append((si, b, b))
        cdict["alpha"].append((si, a, a))
    return mcolors.LinearSegmentedColormap(f"{cmap_name}_centered", cdict)


def gmm_threshold(values, random_state: int = 42) -> dict[str, float]:
    """Two-component Gaussian-mixture threshold for a per-cell metric (Methods).

    The threshold is the point between the two component means where both
    posterior probabilities are equal (grid of 10,000 points). ΔBIC compares
    the two-component to a one-component fit (positive favours two).
    """
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    X = x[np.isfinite(x)][:, None]
    gmm1 = GaussianMixture(n_components=1, random_state=random_state).fit(X)
    gmm2 = GaussianMixture(n_components=2, random_state=random_state).fit(X)
    order = np.argsort(gmm2.means_.ravel())
    means = gmm2.means_.ravel()[order]
    grid = np.linspace(means[0], means[1], 10_000)[:, None]
    probs = gmm2.predict_proba(grid)[:, order]
    threshold = grid[np.argmin(np.abs(probs[:, 0] - probs[:, 1])), 0]
    return {
        "threshold": threshold,
        "mean_low": means[0],
        "mean_high": means[1],
        "delta_bic": gmm1.bic(X) - gmm2.bic(X),
    }


# -----------------------------------------------------------------------------
# Correlation heatmap
# -----------------------------------------------------------------------------

def plot_correlation_heatmap(
    fig,
    ax,
    corr: pd.DataFrame,
    modules: dict[str, dict[str, str]],
    cell_size: float = 0.55,
    metric_spacing: float = 0.6,
    module_gap: float = 0.2,
    module_label_offset: float = -0.34,
    cbar_rect: tuple[float, float, float, float] = (0.45, 0.15, 0.30, 0.012),
    cbar_label: str = "Spearman correlation",
) -> None:
    """Square heatmap of ``corr`` with gaps and bold labels between modules."""
    labels = [label for metrics in modules.values() for label in metrics.values()]

    positions, module_ranges, current = [], {}, 0.0
    for module, module_metrics in modules.items():
        module_positions = current + np.arange(len(module_metrics)) * metric_spacing
        positions.extend(module_positions)
        module_ranges[module] = (module_positions[0], module_positions[-1])
        current = module_positions[-1] + metric_spacing + module_gap
    positions = np.asarray(positions, dtype=float)

    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    cmap = plt.get_cmap("RdBu_r")
    half = cell_size / 2
    for i, y in enumerate(positions):
        for j, x in enumerate(positions):
            value = corr.iloc[i, j]
            ax.add_patch(
                Rectangle(
                    (x - half, y - half), cell_size, cell_size,
                    facecolor=cmap(norm(value)) if np.isfinite(value) else "white",
                    edgecolor="none",
                )
            )

    ax.set_xticks(positions, labels=labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(positions, labels=labels)
    ax.tick_params(axis="both", labelsize=FONTSIZE, length=0, pad=2)

    for module, (start, end) in module_ranges.items():
        centre = (start + end) / 2
        ax.text(
            centre, 1.02, module, transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=6, fontweight="bold",
        )
        ax.text(
            module_label_offset, centre, module, transform=ax.get_yaxis_transform(),
            ha="center", va="center", rotation=90, fontsize=6, fontweight="bold", clip_on=False,
        )

    margin = metric_spacing / 2
    ax.set_xlim(positions[0] - margin, positions[-1] + margin)
    ax.set_ylim(positions[-1] + margin, positions[0] - margin)
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(False)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes(list(cbar_rect))
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label(cbar_label, fontsize=6)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.ax.tick_params(labelsize=FONTSIZE, length=2, width=0.5)
    cbar.outline.set_linewidth(0.5)
