#!/usr/bin/env python3
"""Generate segmentation-error simulations and run SegTraQ.

Experiments
-----------
baseline
undersegmented_1_f0.2 ... undersegmented_1_f0.8
    Remove a fraction of cells.

undersegmented_2_f0.2 ... undersegmented_2_f0.8
    Merge nearest-neighbor cell pairs involving the requested cell fraction.

oversegmented_f0.2 ... oversegmented_f0.8
    Split the requested fraction of cells into two or three fragments.

Each analyzed SpatialData object is written to:
    <output_dir>/<experiment_name>.zarr

The script also creates two dictionaries in ``main``:
    sdata_dict
    segtraq_dict
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
import scipy.sparse as sp
import spatialdata as sd
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.ops import split, unary_union
from spatialdata.models import PointsModel, ShapesModel, TableModel

from STpuppeteer.simulation import (
    SimulationConfig,
    SpotlessSimulator,
    make_celltype_specs,
    make_gene_programs,
)
from STpuppeteer.simulation.config import MorphologySpec

import segtraq


FRACTIONS = (0.2, 0.4, 0.6, 0.8)
SEED = 42
N_CELLS = 500
CELL_TYPES = (
    "round_small",
    "round_medium",
    "round_large",
    "elongated_short",
    "elongated_long",
)

CELLS_KEY = "cells"
NUCLEI_KEY = "nuclei"
POINTS_KEY = "transcripts"
TABLE_KEY = "counts"

CELL_ID_KEY = "cell_id"
TABLE_CELL_ID_KEY = "instance_id"
GENE_KEY = "feature_name"
CELLTYPE_KEY = "celltype"


# -----------------------------------------------------------------------------
# Baseline simulation and marker construction
# -----------------------------------------------------------------------------

def create_baseline(output_path: Path, seed: int = SEED) -> sd.SpatialData:
    """Create the baseline exactly as in the morphology notebook."""
    programs, gene_names = make_gene_programs(
        n_programs=5,
        n_genes_per_program=50,
        n_hk_genes=50, 
        overlap=0, #makes the gene programs themselves disjoint
        seed=seed,
    )

    cell_type_specs = make_celltype_specs(
        cell_types=list(CELL_TYPES),
        proportions=[0.2] * len(CELL_TYPES),
        program_names=[program.name for program in programs],
        variability_fraction=np.zeros((len(CELL_TYPES), 1)),
        drift=0, # makes each cell type activate only its assigned primary program
        seed=seed,
    )

    celltype_morphology = {
        "round_small": MorphologySpec(mean_area=14.0, elongation=1.0),
        "round_medium": MorphologySpec(mean_area=24.0, elongation=1.0),
        "round_large": MorphologySpec(mean_area=40.0, elongation=1.0),
        "elongated_short": MorphologySpec(mean_area=24.0, elongation=2.0),
        "elongated_long": MorphologySpec(mean_area=24.0, elongation=3.5),
    }

    baseline_config = SimulationConfig(
        n_cells=N_CELLS,
        seed=seed,
        programs=programs,
        gene_names=gene_names,
        cell_type_specs=cell_type_specs,
        celltype_morphology=celltype_morphology,
        default_morphology=MorphologySpec.default(),
        expression_baseline=0, # baseline expression of foreign marker
        leakage_by_celltype=0.0,
    )

    baseline_simulator = SpotlessSimulator(baseline_config)
    baseline_simulator.run_full_simulation()

    return baseline_simulator.save_spatialdata(
        output_path,
        overwrite=True,
    )


def markers_from_sim(
    df: pd.DataFrame,
    feature_col: str = "feature_name",
    primary_program_col: str = "primary_program",
    exp_loading_suffix: str = "_exp_loading",
    exclude_programs: tuple[str, ...] = ("Universal", "none"),
) -> dict[str, dict[str, list[str]]]:
    """Derive positive and negative markers from STPuppeteer's program model."""
    exp_cols = [c for c in df.columns if c.endswith(exp_loading_suffix)]
    if not exp_cols:
        raise ValueError(
            f"No columns ending in {exp_loading_suffix!r} were found."
        )

    celltypes = [c[:-len(exp_loading_suffix)] for c in exp_cols]
    marker_df = df.loc[
        ~df[primary_program_col].isin(exclude_programs)
    ].copy()
    candidate_programs = marker_df[primary_program_col].unique().tolist()

    primary_program = {}
    for celltype in celltypes:
        exp_col = f"{celltype}{exp_loading_suffix}"
        scores = {
            program: marker_df.loc[
                marker_df[primary_program_col] == program, exp_col
            ].mean()
            for program in candidate_programs
        }
        primary_program[celltype] = max(scores, key=scores.get)

    markers = {}
    for celltype, program in primary_program.items():
        other_programs = {
            other_program
            for other_celltype, other_program in primary_program.items()
            if other_celltype != celltype and other_program != program
        }
        markers[celltype] = {
            "positive": marker_df.loc[
                marker_df[primary_program_col] == program, feature_col
            ].tolist(),
            "negative": marker_df.loc[
                marker_df[primary_program_col].isin(other_programs), feature_col
            ].tolist(),
        }

    return markers


# -----------------------------------------------------------------------------
# General helpers
# -----------------------------------------------------------------------------

def _shapes_with_cell_id(sdata: sd.SpatialData) -> gpd.GeoDataFrame:
    """Return cell shapes with a unique string ``cell_id`` column."""
    shapes = sdata.shapes[CELLS_KEY].copy()

    if CELL_ID_KEY not in shapes.columns:
        shapes[CELL_ID_KEY] = shapes.index

    shapes[CELL_ID_KEY] = shapes[CELL_ID_KEY].astype(str)

    # Avoid GeoPandas reset_index collisions such as an existing ``index`` or
    # ``level_0`` column.
    shapes = shapes.drop(columns=["index", "level_0"], errors="ignore")
    shapes = shapes.reset_index(drop=True)

    if not shapes[CELL_ID_KEY].is_unique:
        raise ValueError("Cell shape IDs are not unique.")

    if CELLTYPE_KEY not in shapes.columns:
        raise KeyError(
            f"Cell shapes must contain '{CELLTYPE_KEY}' so it can be added "
            "to the rebuilt count tables."
        )

    return gpd.GeoDataFrame(shapes, geometry="geometry", crs=shapes.crs)


def _transcript_dataframe(sdata: sd.SpatialData) -> pd.DataFrame:
    """Materialize transcripts as a clean pandas DataFrame."""
    tx = sdata.points[POINTS_KEY].compute().copy()
    tx = tx.drop(columns=["geometry", "index", "level_0"], errors="ignore")
    return tx.reset_index(drop=True)


def ensure_celltypes_in_table(sdata: sd.SpatialData) -> None:
    """Add or refresh ``celltype`` in the baseline table from cell shapes."""
    table = sdata.tables[TABLE_KEY]
    shapes = _shapes_with_cell_id(sdata)

    celltype_map = shapes.set_index(CELL_ID_KEY)[CELLTYPE_KEY]
    obs_ids = table.obs[TABLE_CELL_ID_KEY].astype(str)

    mapped = obs_ids.map(celltype_map)
    if mapped.isna().any():
        missing = obs_ids[mapped.isna()].unique()[:10].tolist()
        raise ValueError(
            "Could not map cell types to all baseline table rows. "
            f"Example missing IDs: {missing}"
        )

    table.obs[CELLTYPE_KEY] = pd.Categorical(mapped.to_numpy())


def assign_transcripts_to_shapes(
    tx: pd.DataFrame,
    shapes: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Assign each transcript to the first polygon containing it."""
    tx = tx.copy().reset_index(drop=True)
    shapes = shapes.copy()

    tx_points = gpd.GeoDataFrame(
        tx.drop(columns=CELL_ID_KEY, errors="ignore")
        .reset_index(names="_tx_index"),
        geometry=gpd.points_from_xy(tx["x"], tx["y"]),
        crs=shapes.crs,
    )

    joined = gpd.sjoin(
        tx_points,
        shapes[[CELL_ID_KEY, "geometry"]],
        how="left",
        predicate="within",
    )

    # In the unlikely event of overlapping polygons, retain the first match.
    assignment = (
        joined.drop_duplicates("_tx_index")
        .set_index("_tx_index")[CELL_ID_KEY]
        .reindex(range(len(tx)))
    )

    tx[CELL_ID_KEY] = assignment.astype("string").to_numpy()
    return tx


def build_count_table(
    tx: pd.DataFrame,
    shapes: gpd.GeoDataFrame,
    original_table: ad.AnnData,
) -> ad.AnnData:
    """Build a raw cell-by-gene count table including cell types."""
    shapes = shapes.copy()
    shapes[CELL_ID_KEY] = shapes[CELL_ID_KEY].astype(str)

    cell_ids = shapes[CELL_ID_KEY].tolist()
    gene_names = original_table.var_names.astype(str).tolist()

    assigned = tx.loc[
        tx[CELL_ID_KEY].notna(),
        [CELL_ID_KEY, GENE_KEY],
    ].copy()

    assigned[CELL_ID_KEY] = assigned[CELL_ID_KEY].astype(str)
    assigned[GENE_KEY] = assigned[GENE_KEY].astype(str)

    assigned = assigned.loc[
        assigned[CELL_ID_KEY].isin(cell_ids)
        & assigned[GENE_KEY].isin(gene_names)
    ]

    rows = pd.Categorical(
        assigned[CELL_ID_KEY],
        categories=cell_ids,
    ).codes
    cols = pd.Categorical(
        assigned[GENE_KEY],
        categories=gene_names,
    ).codes

    counts = sp.csr_matrix(
        (
            np.ones(len(assigned), dtype=np.int32),
            (rows, cols),
        ),
        shape=(len(cell_ids), len(gene_names)),
        dtype=np.int32,
    )

    obs = shapes.set_index(CELL_ID_KEY)[[CELLTYPE_KEY]].copy()
    obs.index = obs.index.astype(str)
    obs.index.name = TABLE_CELL_ID_KEY
    obs[TABLE_CELL_ID_KEY] = obs.index
    obs["region"] = CELLS_KEY
    obs[CELLTYPE_KEY] = pd.Categorical(obs[CELLTYPE_KEY])

    var = original_table.var.copy()
    var.index = var.index.astype(str)
    var = var.reindex(gene_names)

    table = ad.AnnData(X=counts, obs=obs, var=var)

    return TableModel.parse(
        table,
        region=CELLS_KEY,
        region_key="region",
        instance_key=TABLE_CELL_ID_KEY,
    )


def make_perturbed_sdata(
    source: sd.SpatialData,
    shapes: gpd.GeoDataFrame,
    tx: pd.DataFrame,
) -> sd.SpatialData:
    """Replace cells, transcripts, and counts in a copied SpatialData object."""
    result = copy.deepcopy(source)

    shapes = shapes.copy()
    shapes[CELL_ID_KEY] = shapes[CELL_ID_KEY].astype(str)
    shapes = shapes.set_index(CELL_ID_KEY, drop=False)
    shapes.index.name = None

    shapes_transform = source.shapes[CELLS_KEY].attrs.get("transform")
    points_transform = source.points[POINTS_KEY].attrs.get("transform")

    result.shapes[CELLS_KEY] = ShapesModel.parse(shapes)
    result.points[POINTS_KEY] = PointsModel.parse(tx)

    if shapes_transform is not None:
        result.shapes[CELLS_KEY].attrs["transform"] = shapes_transform
    if points_transform is not None:
        result.points[POINTS_KEY].attrs["transform"] = points_transform

    result.tables[TABLE_KEY] = build_count_table(
        tx=tx,
        shapes=shapes,
        original_table=source.tables[TABLE_KEY],
    )

    return result


# -----------------------------------------------------------------------------
# Undersegmentation 1: remove cells
# -----------------------------------------------------------------------------

def simulate_undersegmented_1(
    sdata: sd.SpatialData,
    fraction: float,
    seed: int,
) -> sd.SpatialData:
    """Remove a fraction of cells and reassign their transcripts to background."""
    rng = np.random.default_rng(seed)
    shapes = _shapes_with_cell_id(sdata)
    tx = _transcript_dataframe(sdata)

    n_remove = round(fraction * len(shapes))
    removed_ids = set(
        rng.choice(
            shapes[CELL_ID_KEY].to_numpy(),
            size=n_remove,
            replace=False,
        )
    )

    new_shapes = shapes.loc[
        ~shapes[CELL_ID_KEY].isin(removed_ids)
    ].copy()

    new_tx = assign_transcripts_to_shapes(tx, new_shapes)
    return make_perturbed_sdata(sdata, new_shapes, new_tx)


# -----------------------------------------------------------------------------
# Undersegmentation 2: merge nearest neighbors
# -----------------------------------------------------------------------------

def select_neighbor_pairs(
    shapes: gpd.GeoDataFrame,
    fraction: float,
    seed: int,
) -> list[tuple[int, int]]:
    """Select non-overlapping nearest-neighbor pairs.

    ``fraction`` denotes the fraction of original cells participating in merges.
    """
    rng = np.random.default_rng(seed)

    centroids = shapes.geometry.centroid
    coords = np.column_stack([centroids.x, centroids.y])
    tree = cKDTree(coords)

    n_pairs = int(len(shapes) * fraction) // 2
    available = set(range(len(shapes)))
    pairs: list[tuple[int, int]] = []

    for i in rng.permutation(len(shapes)):
        i = int(i)
        if i not in available:
            continue

        _, neighbors = tree.query(coords[i], k=len(shapes))
        j = next(
            (
                int(candidate)
                for candidate in np.atleast_1d(neighbors)
                if int(candidate) != i and int(candidate) in available
            ),
            None,
        )

        if j is not None:
            pairs.append((i, j))
            available -= {i, j}

        if len(pairs) >= n_pairs:
            break

    if len(pairs) != n_pairs:
        raise RuntimeError(
            f"Requested {n_pairs} merge pairs but selected {len(pairs)}."
        )

    return pairs


def simulate_undersegmented_2(
    sdata: sd.SpatialData,
    fraction: float,
    seed: int,
) -> sd.SpatialData:
    """Merge nearest-neighbor pairs involving the requested cell fraction."""
    rng = np.random.default_rng(seed)

    shapes = _shapes_with_cell_id(sdata)
    tx = _transcript_dataframe(sdata)

    pairs = select_neighbor_pairs(shapes, fraction=fraction, seed=seed)
    paired_indices = {idx for pair in pairs for idx in pair}

    unchanged = shapes.loc[
        ~shapes.index.isin(paired_indices)
    ].copy()

    unchanged["is_heterotypic_merge"] = False

    merged_rows: list[dict[str, Any]] = []

    for i, j in pairs:
        first = shapes.loc[i]
        second = shapes.loc[j]

        first_id = str(first[CELL_ID_KEY])
        second_id = str(second[CELL_ID_KEY])

        first_type = str(first[CELLTYPE_KEY])
        second_type = str(second[CELLTYPE_KEY])

        if first_type == second_type:
            merged_celltype = first_type
        else:
            merged_celltype = str(
                rng.choice([first_type, second_type])
            )

        is_heterotypic = first_type != second_type
        merged_rows.append(
            {
                CELL_ID_KEY: f"merged_{first_id}_{second_id}",
                CELLTYPE_KEY: merged_celltype,
                "source_cell_ids": (first_id, second_id),
                "source_celltypes": (first_type, second_type),
                "is_heterotypic_merge": is_heterotypic,
                "geometry": unary_union(
                    [first.geometry, second.geometry]
                ).convex_hull,
            }
        )

    merged = gpd.GeoDataFrame(
        merged_rows,
        geometry="geometry",
        crs=shapes.crs,
    )

    new_shapes = gpd.GeoDataFrame(
        pd.concat([unchanged, merged], ignore_index=True),
        geometry="geometry",
        crs=shapes.crs,
    )
    new_shapes[CELL_ID_KEY] = new_shapes[CELL_ID_KEY].astype(str)

    new_tx = assign_transcripts_to_shapes(tx, new_shapes)
    return make_perturbed_sdata(sdata, new_shapes, new_tx)


# -----------------------------------------------------------------------------
# Oversegmentation: split cells
# -----------------------------------------------------------------------------

def split_polygon_randomly(
    polygon: Any,
    n_parts: int,
    rng: np.random.Generator,
) -> list[Any]:
    """Split one polygon into two or three sufficiently large pieces."""
    minx, miny, maxx, maxy = polygon.bounds
    diagonal = np.hypot(maxx - minx, maxy - miny)

    for _ in range(30):
        angle = rng.uniform(0, np.pi)
        centre = polygon.centroid

        dx = np.cos(angle) * diagonal * 2
        dy = np.sin(angle) * diagonal * 2

        line = LineString(
            [
                (centre.x - dx, centre.y - dy),
                (centre.x + dx, centre.y + dy),
            ]
        )

        pieces = [
            piece
            for piece in split(polygon, line).geoms
            if piece.area > polygon.area * 0.05
        ]

        if len(pieces) < 2:
            continue

        pieces = sorted(pieces, key=lambda piece: piece.area, reverse=True)

        if n_parts == 2:
            return pieces[:2]

        largest = pieces[0]
        second_centre = largest.centroid
        second_angle = angle + rng.uniform(np.pi / 4, 3 * np.pi / 4)

        dx = np.cos(second_angle) * diagonal * 2
        dy = np.sin(second_angle) * diagonal * 2

        second_line = LineString(
            [
                (second_centre.x - dx, second_centre.y - dy),
                (second_centre.x + dx, second_centre.y + dy),
            ]
        )

        largest_parts = [
            piece
            for piece in split(largest, second_line).geoms
            if piece.area > polygon.area * 0.05
        ]

        if len(largest_parts) >= 2:
            return largest_parts[:2] + pieces[1:2]

    if n_parts == 3:
        return split_polygon_randomly(polygon, n_parts=2, rng=rng)

    raise RuntimeError("Could not split polygon after 30 attempts.")


def simulate_oversegmented(
    sdata: sd.SpatialData,
    fraction: float,
    seed: int,
) -> sd.SpatialData:
    """Split the requested fraction of cells into two or three fragments."""
    rng = np.random.default_rng(seed)
    shapes = _shapes_with_cell_id(sdata)
    tx = _transcript_dataframe(sdata)

    selected = set(
        rng.choice(
            shapes.index.to_numpy(),
            size=round(len(shapes) * fraction),
            replace=False,
        )
    )

    unchanged = shapes.loc[
        ~shapes.index.isin(selected)
    ].copy()

    split_rows: list[dict[str, Any]] = []

    for index in selected:
        row = shapes.loc[index]
        original_id = str(row[CELL_ID_KEY])

        pieces = split_polygon_randomly(
            row.geometry,
            n_parts=int(rng.choice([2, 3])),
            rng=rng,
        )

        for part_number, geometry in enumerate(pieces, start=1):
            new_row = row.drop("geometry").to_dict()
            new_row.update(
                {
                    CELL_ID_KEY: f"{original_id}_split_{part_number}",
                    "parent_cell_id": original_id,
                    "geometry": geometry,
                }
            )
            split_rows.append(new_row)

    split_shapes = gpd.GeoDataFrame(
        split_rows,
        geometry="geometry",
        crs=shapes.crs,
    )

    new_shapes = gpd.GeoDataFrame(
        pd.concat([unchanged, split_shapes], ignore_index=True),
        geometry="geometry",
        crs=shapes.crs,
    )
    new_shapes[CELL_ID_KEY] = new_shapes[CELL_ID_KEY].astype(str)

    new_tx = assign_transcripts_to_shapes(tx, new_shapes)
    return make_perturbed_sdata(sdata, new_shapes, new_tx)


# -----------------------------------------------------------------------------
# SegTraQ
# -----------------------------------------------------------------------------

def initialize_segtraq(sdata: sd.SpatialData) -> segtraq.SegTraQ:
    """Initialize SegTraQ consistently for all experiments."""
    return segtraq.SegTraQ(
        sdata,
        images_key=None,
        shapes_key=CELLS_KEY,
        nucleus_shapes_key=NUCLEI_KEY,
        tables_key=TABLE_KEY,
        tables_cell_id_key=TABLE_CELL_ID_KEY,
        points_key=POINTS_KEY,
        points_background_id=None,
        points_cell_id_key=CELL_ID_KEY,
        points_gene_key=GENE_KEY,
        tables_area_key=None,
        tables_centroid_x_key=None,
        tables_centroid_y_key=None,
        filter_kwargs={"min_qv": None, "control_prefixes": ["hk_"]},
    )


def run_segtraq(
    st: segtraq.SegTraQ,
    markers: dict[str, dict[str, list[str]]],
    adata_ref: ad.AnnData,
) -> None:
    """Run the SegTraQ modules used in the morphology simulation."""
    st.run_baseline()
    st.run_clustering_stability(purity_kwargs={"resolution": 0.2}, ari_kwargs={"resolution": 0.2},
                                connectedness_kwargs={"resolution": 0.2}, silhouette_kwargs={"resolution": 0.2})
    st.run_region_similarity(
        )

    st.run_supervised(
        adata_ref=adata_ref,
        ref_cell_type=CELLTYPE_KEY,
        cell_type_key=CELLTYPE_KEY,
        markers=markers,
        run_rctd=True
    )

    st.run_point_statistics()


def make_experiment_name(kind: str, fraction: float | None = None) -> str:
    """Create stable, readable experiment names."""
    if fraction is None:
        return "baseline"
    return f"{kind}_f{fraction:.1f}"


def build_all_experiments(
    baseline: sd.SpatialData,
    fractions: tuple[float, ...] = FRACTIONS,
    seed: int = SEED,
) -> dict[str, sd.SpatialData]:
    """Create the baseline and all twelve perturbed SpatialData objects."""
    ensure_celltypes_in_table(baseline)

    sdata_dict: dict[str, sd.SpatialData] = {
        "baseline": baseline
    }

    simulators = {
        "undersegmented_1": simulate_undersegmented_1,
        "undersegmented_2": simulate_undersegmented_2,
        "oversegmented": simulate_oversegmented,
    }

    for kind, simulator in simulators.items():
        for fraction in fractions:
            name = make_experiment_name(kind, fraction)
            print(f"Creating {name}")
            sdata_dict[name] = simulator(
                baseline,
                fraction=fraction,
                seed=seed,
            )

    return sdata_dict


def analyze_all_experiments(
    sdata_dict: dict[str, sd.SpatialData],
    markers: dict[str, dict[str, list[str]]],
) -> dict[str, segtraq.SegTraQ]:
    """Initialize and run SegTraQ for every SpatialData object."""

    segtraq_dict: dict[str, segtraq.SegTraQ] = {}

    # Preserve the unprocessed baseline as the reference for every experiment.
    adata_ref = sdata_dict["baseline"].tables[TABLE_KEY].copy()

    for name, sdata in sdata_dict.items():
        print(f"Running SegTraQ: {name}")

        st = initialize_segtraq(sdata)

        run_segtraq(
            st,
            markers=markers,
            adata_ref=adata_ref,
        )

        segtraq_dict[name] = st
        sdata_dict[name] = st.sdata

    return segtraq_dict


def write_results(
    sdata_dict: dict[str, sd.SpatialData],
    output_dir: Path,
) -> None:
    """Write every analyzed SpatialData object and a small manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []

    for name, sdata in sdata_dict.items():
        output_path = output_dir / f"{name}.zarr"
        print(f"Writing {output_path}")
        sdata.write(output_path, overwrite=True)

        table = sdata.tables[TABLE_KEY]
        manifest_rows.append(
            {
                "experiment": name,
                "path": str(output_path),
                "n_cells": table.n_obs,
                "n_genes": table.n_vars,
                "total_counts": int(table.X.sum()),
            }
        )

    pd.DataFrame(manifest_rows).to_csv(
        output_dir / "experiment_manifest.csv",
        index=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create the STPuppeteer morphology baseline, generate all "
            "perturbations, and run SegTraQ."
        )
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for the baseline and 13 analyzed Zarr objects.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )
    return parser.parse_args()


def main() -> tuple[
    dict[str, sd.SpatialData],
    dict[str, segtraq.SegTraQ],
]:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = args.output_dir / "morphology_baseline.zarr"
    print(f"Creating baseline: {baseline_path}")
    baseline = create_baseline(
        output_path=baseline_path,
        seed=args.seed,
    )

    print("Creating markers from the simulated gene metadata")
    gene_df = (
        baseline.tables[TABLE_KEY]
        .var
        .reset_index(names=GENE_KEY)
    )
    markers = markers_from_sim(gene_df)

    print("Adding cell types to the baseline count table")
    ensure_celltypes_in_table(baseline)

    sdata_dict = build_all_experiments(
        baseline,
        fractions=FRACTIONS,
        seed=args.seed,
    )

    segtraq_dict = analyze_all_experiments(
        sdata_dict,
        markers=markers,
    )

    write_results(
        sdata_dict,
        output_dir=args.output_dir,
    )

    print("\nFinished experiments:")
    for name in sdata_dict:
        print(f"  - {name}")

if __name__ == "__main__":
    main()