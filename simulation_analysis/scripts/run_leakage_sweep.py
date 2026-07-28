#!/usr/bin/env python3
"""Simulate a leakage sweep and compare two segmentation strategies with SegTraQ.

Saved experiments
-----------------
baseline_raw.zarr and baseline.zarr
    Raw leakage-free simulation and its SegTraQ-evaluated version.

leakage_f0.2_raw.zarr ... leakage_f0.8_raw.zarr
    Raw STPuppeteer simulations.

leakage_f0.2_pseudosegmented.zarr ... leakage_f0.8_pseudosegmented.zarr
    Polygon-pseudosegmented datasets with rebuilt count matrices.

leakage_f0.2_adjusted.zarr ... leakage_f0.8_adjusted.zarr
    Transcript-informed datasets with convex-hull cell masks and unchanged assignments.

Transcripts outside every cell polygon remain unassigned (``pd.NA``) and are
retained in the points element, but excluded from the cell-by-gene count table.

Usage
-----
python run_leakage_segtraq.py \
    --output-dir ../data/leakage_pseudosegmentation_sweep
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import scipy.sparse as sp
import spatialdata as sd
from anndata import AnnData
from shapely.geometry import MultiPoint
from spatialdata.models import PointsModel, ShapesModel, TableModel

from STpuppeteer.simulation import (
    SimulationConfig,
    SpotlessSimulator,
    make_celltype_specs,
    make_gene_programs,
)
from STpuppeteer.simulation.config import MorphologySpec

import segtraq


SEED = 42
N_CELLS = 500
LEAKAGE_VALUES = (0.2, 0.4, 0.6, 0.8)

CELLS_KEY = "cells"
NUCLEI_KEY = "nuclei"
POINTS_KEY = "transcripts"
TABLE_KEY = "counts"
CELL_ID_KEY = "cell_id"
TABLE_CELL_ID_KEY = "instance_id"
GENE_KEY = "feature_name"
CELLTYPE_KEY = "celltype"

CELL_TYPES = (
    "round_small",
    "round_medium",
    "round_large",
    "elongated_short",
    "elongated_long",
)

CELLTYPE_MORPHOLOGY = {
    "round_small": MorphologySpec(mean_area=14.0, elongation=1.0),
    "round_medium": MorphologySpec(mean_area=24.0, elongation=1.0),
    "round_large": MorphologySpec(mean_area=40.0, elongation=1.0),
    "elongated_short": MorphologySpec(mean_area=24.0, elongation=2.0),
    "elongated_long": MorphologySpec(mean_area=24.0, elongation=3.5),
}


def create_simulation_components(seed: int = SEED):
    """Create shared gene programs and cell-type specifications."""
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
        drift=0, # makes each cell type activate only its assigned primary program
        seed=seed,
    )
    return programs, gene_names, cell_type_specs


def simulate_dataset(
    leakage: float,
    programs,
    gene_names,
    cell_type_specs,
    seed: int,
) -> sd.SpatialData:
    """Configure and run one STPuppeteer simulation."""
    config = SimulationConfig(
        n_cells=N_CELLS,
        seed=seed,
        programs=programs,
        gene_names=gene_names,
        cell_type_specs=cell_type_specs,
        celltype_morphology=CELLTYPE_MORPHOLOGY,
        default_morphology=MorphologySpec.default(),
        expression_baseline=1e-8, # baseline expression of foreign marker
        #leakage_by_celltype=[leakage] * len(CELL_TYPES),
        leakage_by_celltype=[leakage, 0.0, 0.0, leakage, 0.0]
    )
    simulator = SpotlessSimulator(config)
    simulator.run_full_simulation()

    return simulator


def get_shapes_frame(sdata: sd.SpatialData) -> gpd.GeoDataFrame:
    """Return cell polygons with unique string cell IDs."""
    shapes = sdata.shapes[CELLS_KEY].copy()
    if CELL_ID_KEY not in shapes.columns:
        shapes[CELL_ID_KEY] = shapes.index
    shapes[CELL_ID_KEY] = shapes[CELL_ID_KEY].astype(str)
    shapes = shapes.drop(columns=["index", "level_0"], errors="ignore") # not necessary
    shapes = shapes.reset_index(drop=True)
    if not shapes[CELL_ID_KEY].is_unique:
        raise ValueError("Cell shape IDs are not unique.")
    return gpd.GeoDataFrame(shapes, geometry="geometry", crs=shapes.crs)


def get_transcript_frame(sdata: sd.SpatialData) -> pd.DataFrame:
    """Materialize transcripts as a clean pandas DataFrame."""
    tx = sdata.points[POINTS_KEY].compute().copy()
    return tx.drop(columns=["geometry", "index", "level_0"], errors="ignore").reset_index(drop=True)#not necessary


def ensure_celltypes_in_table(sdata: sd.SpatialData) -> None:
    """Map cell types from cell polygons into the count-table observations."""
    shapes = get_shapes_frame(sdata)
    if CELLTYPE_KEY not in shapes.columns:
        raise KeyError(f"Cell shapes do not contain {CELLTYPE_KEY!r}.")

    table = sdata.tables[TABLE_KEY]
    celltype_map = shapes.set_index(CELL_ID_KEY)[CELLTYPE_KEY]
    obs_ids = table.obs[TABLE_CELL_ID_KEY].astype(str)
    mapped = obs_ids.map(celltype_map)
    if mapped.isna().any():
        missing = obs_ids[mapped.isna()].unique()[:10].tolist()
        raise ValueError(f"Could not map cell types for IDs such as {missing}.")
    table.obs[CELLTYPE_KEY] = pd.Categorical(mapped.to_numpy())


def map_celltypes_to_transcripts(sdata: sd.SpatialData) -> None:
    """Map table cell types onto transcripts using their cell assignments."""
    tx = get_transcript_frame(sdata)
    table = sdata.tables[TABLE_KEY]

    celltype_map = table.obs.set_index(TABLE_CELL_ID_KEY)[CELLTYPE_KEY]
    tx[CELLTYPE_KEY] = pd.Categorical(
        tx[CELL_ID_KEY].map(celltype_map),
        categories=table.obs[CELLTYPE_KEY].cat.categories,
    )

    point_transform = copy.deepcopy(sdata.points[POINTS_KEY].attrs.get("transform"))
    sdata.points[POINTS_KEY] = PointsModel.parse(tx)
    if point_transform is not None:
        sdata.points[POINTS_KEY].attrs["transform"] = point_transform


def assign_transcripts_by_geometry(
    transcripts: pd.DataFrame,
    shapes: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Assign transcripts to intersecting polygons; leave non-overlaps unassigned.

    If a point intersects multiple polygons, the polygon with the nearest
    centroid is selected.
    """
    tx = transcripts.copy().reset_index(drop=True)
    shapes = shapes.copy().reset_index(drop=True)
    shapes[CELL_ID_KEY] = shapes[CELL_ID_KEY].astype(str)

    tx_points = gpd.GeoDataFrame(
        tx.drop(columns=[CELL_ID_KEY, "geometry"], errors="ignore") #geometry not necessary
        .reset_index(names="_tx_index"),
        geometry=gpd.points_from_xy(tx["x"], tx["y"]),
        crs=shapes.crs,
    )

    joined = gpd.sjoin(
        tx_points,
        shapes[[CELL_ID_KEY, "geometry"]],
        how="left",
        predicate="intersects",
    )

    if joined["_tx_index"].duplicated().any():
        centroids = shapes.set_index(CELL_ID_KEY).geometry.centroid
        joined["_centroid_distance"] = joined.apply(
            lambda row: (
                row.geometry.distance(centroids.loc[str(row[CELL_ID_KEY])])
                if pd.notna(row[CELL_ID_KEY])
                else np.inf
            ),
            axis=1,
        )
        joined = joined.sort_values(
            ["_tx_index", "_centroid_distance"], kind="stable"
        )

    assignment = (
        joined.drop_duplicates("_tx_index")
        .set_index("_tx_index")[CELL_ID_KEY]
        .reindex(range(len(tx)))
        .astype("string")
    )
    tx[CELL_ID_KEY] = assignment.to_numpy()
    return tx


def rebuild_count_table(
    transcripts: pd.DataFrame,
    shapes: gpd.GeoDataFrame,
    original_table: AnnData,
) -> AnnData:
    """Recompute the raw cell-by-gene matrix from geometric assignments."""
    shapes = shapes.copy()
    shapes[CELL_ID_KEY] = shapes[CELL_ID_KEY].astype(str)
    cell_ids = shapes[CELL_ID_KEY].tolist()
    gene_names = original_table.var_names.astype(str).tolist()

    assigned = transcripts.loc[
        transcripts[CELL_ID_KEY].notna(), [CELL_ID_KEY, GENE_KEY]
    ].copy()
    assigned[CELL_ID_KEY] = assigned[CELL_ID_KEY].astype(str)
    assigned[GENE_KEY] = assigned[GENE_KEY].astype(str)
    assigned = assigned.loc[
        assigned[CELL_ID_KEY].isin(cell_ids)
        & assigned[GENE_KEY].isin(gene_names)
    ]

    row_codes = pd.Categorical(assigned[CELL_ID_KEY], categories=cell_ids).codes
    col_codes = pd.Categorical(assigned[GENE_KEY], categories=gene_names).codes
    counts = sp.csr_matrix(
        (np.ones(len(assigned), dtype=np.int32), (row_codes, col_codes)),
        shape=(len(cell_ids), len(gene_names)),
        dtype=np.int32,
    )

    obs_columns = [c for c in [CELLTYPE_KEY] if c in shapes.columns]
    obs = shapes.set_index(CELL_ID_KEY)[obs_columns].copy()
    obs.index = obs.index.astype(str)
    obs.index.name = TABLE_CELL_ID_KEY
    obs[TABLE_CELL_ID_KEY] = obs.index
    obs["region"] = CELLS_KEY

    var = original_table.var.copy()
    var.index = var.index.astype(str)
    var = var.reindex(gene_names)

    table = AnnData(X=counts, obs=obs, var=var)
    return TableModel.parse(
        table,
        region=CELLS_KEY,
        region_key="region",
        instance_key=TABLE_CELL_ID_KEY,
    )


def apply_pseudosegmentation(sdata: sd.SpatialData) -> dict[str, float | int]:
    """Replace assignments geometrically and rebuild the count table in place."""
    shapes = get_shapes_frame(sdata)
    tx = get_transcript_frame(sdata)
    reassigned = assign_transcripts_by_geometry(tx, shapes)

    point_transform = copy.deepcopy(sdata.points[POINTS_KEY].attrs.get("transform"))
    sdata.points[POINTS_KEY] = PointsModel.parse(
        reassigned,
    )
    if point_transform is not None:
        sdata.points[POINTS_KEY].attrs["transform"] = point_transform

    sdata.tables[TABLE_KEY] = rebuild_count_table(
        transcripts=reassigned,
        shapes=shapes,
        original_table=sdata.tables[TABLE_KEY],
    )



def apply_transcript_informed_segmentation(
    sdata: sd.SpatialData,
    fallback_buffer: float = 0.5,
) -> None:
    """Replace cell polygons with convex hulls of assigned transcripts.

    Transcript-to-cell assignments and the count matrix are left unchanged.
    Cells with fewer than three non-collinear transcript positions are buffered
    to obtain polygon geometries. If a cell has no assigned transcripts, its
    original polygon is retained.
    """
    tx = get_transcript_frame(sdata)
    original_shapes = get_shapes_frame(sdata)

    shape_transform = copy.deepcopy(
        sdata.shapes[CELLS_KEY].attrs.get("transform")
    )

    assigned = tx.loc[
        tx[CELL_ID_KEY].notna(),
        [CELL_ID_KEY, "x", "y"],
    ].copy()
    assigned[CELL_ID_KEY] = assigned[CELL_ID_KEY].astype(str)

    adjusted_geometries = {}
    for cell_id, group in assigned.groupby(CELL_ID_KEY, sort=False):
        coordinates = group[["x", "y"]].drop_duplicates().to_numpy()
        hull = MultiPoint(coordinates).convex_hull

        if hull.geom_type in {"Point", "LineString"}:
            hull = hull.buffer(fallback_buffer)

        adjusted_geometries[str(cell_id)] = hull

    adjusted_shapes = original_shapes.copy()
    original_geometry = original_shapes.set_index(CELL_ID_KEY).geometry
    adjusted_shapes["geometry"] = adjusted_shapes[CELL_ID_KEY].map(
        adjusted_geometries
    )

    missing = adjusted_shapes["geometry"].isna()
    if missing.any():
        adjusted_shapes.loc[missing, "geometry"] = (
            adjusted_shapes.loc[missing, CELL_ID_KEY].map(original_geometry)
        )

    adjusted_shapes = gpd.GeoDataFrame(
        adjusted_shapes,
        geometry="geometry",
        crs=original_shapes.crs,
    )

    sdata.shapes[CELLS_KEY] = ShapesModel.parse(adjusted_shapes)
    if shape_transform is not None:
        sdata.shapes[CELLS_KEY].attrs["transform"] = shape_transform

def markers_from_sim(
    df: pd.DataFrame,
    feature_col: str = GENE_KEY,
    primary_program_col: str = "primary_program",
    exp_loading_suffix: str = "_exp_loading",
    exclude_programs: tuple[str, ...] = ("Universal", "none"),
) -> dict[str, dict[str, list[str]]]:
    """Derive positive and negative markers from STPuppeteer metadata."""
    exp_cols = [c for c in df.columns if c.endswith(exp_loading_suffix)]
    if not exp_cols:
        raise ValueError(f"No columns ending in {exp_loading_suffix!r} were found.")

    celltypes = [c[: -len(exp_loading_suffix)] for c in exp_cols]
    marker_df = df.loc[~df[primary_program_col].isin(exclude_programs)].copy()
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
            p for ct, p in primary_program.items() if ct != celltype and p != program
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


def initialize_segtraq(sdata: sd.SpatialData) -> segtraq.SegTraQ:
    """Initialize SegTraQ exactly as in the morphology sweep."""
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
        filter_kwargs={"min_qv": None},
    )


def run_segtraq(
    st: segtraq.SegTraQ,
    markers: dict[str, dict[str, list[str]]],
) -> None:
    """Run the same SegTraQ modules as in the morphology sweep."""
    st.run_baseline()
    st.run_clustering_stability(purity_kwargs={"resolution": 0.2}, ari_kwargs={"resolution": 0.2},
                                connectedness_kwargs={"resolution": 0.2}, silhouette_kwargs={"resolution": 0.2})
    st.run_region_similarity()
    st.run_supervised(cell_type_key=CELLTYPE_KEY, markers=markers)
    st.run_point_statistics()


def analyze_and_write(
    sdata: sd.SpatialData,
    name: str,
    output_dir: Path,
    markers: dict[str, dict[str, list[str]]],
) -> tuple[sd.SpatialData, segtraq.SegTraQ]:
    """Run SegTraQ and write the analyzed SpatialData object."""
    ensure_celltypes_in_table(sdata)
    st = initialize_segtraq(sdata)
    run_segtraq(st, markers=markers)
    final_sdata = st.sdata
    final_path = output_dir / f"{name}.zarr"
    final_sdata.write(final_path, overwrite=True)
    return final_sdata, st


def run_sweep(
    output_dir: Path,
    leakage_values: tuple[float, ...] = LEAKAGE_VALUES,
    seed: int = SEED,
) -> tuple[dict[str, sd.SpatialData], dict[str, segtraq.SegTraQ]]:
    """Run baseline, pseudosegmented, and transcript-informed experiments."""
    output_dir.mkdir(parents=True, exist_ok=True)
    programs, gene_names, cell_type_specs = create_simulation_components(seed)

    sdata_dict: dict[str, sd.SpatialData] = {}
    segtraq_dict: dict[str, segtraq.SegTraQ] = {}

    baseline_simulator = simulate_dataset(
        leakage=0.0,
        programs=programs,
        gene_names=gene_names,
        cell_type_specs=cell_type_specs,
        seed=seed,
    )
    baseline_raw_path = output_dir / "baseline_raw.zarr"
    baseline = baseline_simulator.save_spatialdata(
        baseline_raw_path, overwrite=True
    )
    ensure_celltypes_in_table(baseline)
    map_celltypes_to_transcripts(baseline)
    baseline.write(
        baseline_raw_path.parent / f"{baseline_raw_path.stem}_ct{baseline_raw_path.suffix}",
        overwrite=True,
    )

    markers = markers_from_sim(
        baseline.tables[TABLE_KEY].var.reset_index(names=GENE_KEY)
    )

    print("Running SegTraQ: baseline")
    baseline, baseline_st = analyze_and_write(
        baseline, "baseline", output_dir, markers
    )
    sdata_dict["baseline"] = baseline
    segtraq_dict["baseline"] = baseline_st

    for leakage in leakage_values:
        base_name = f"leakage_f{leakage:.1f}"
        print(f"Simulating: {base_name}")

        simulator = simulate_dataset(
            leakage=leakage,
            programs=programs,
            gene_names=gene_names,
            cell_type_specs=cell_type_specs,
            seed=seed,
        )

        raw_path = output_dir / f"{base_name}_raw.zarr"
        raw_sdata = simulator.save_spatialdata(raw_path, overwrite=True)
        ensure_celltypes_in_table(raw_sdata)
        map_celltypes_to_transcripts(raw_sdata)
        raw_sdata.write(
            raw_path.parent / f"{raw_path.stem}_ct{raw_path.suffix}",
            overwrite=True,
        )

        # Branch 1: polygon-based pseudosegmentation.
        pseudosegmented_name = f"{base_name}_pseudosegmented"
        pseudosegmented = sd.read_zarr(raw_path)
        ensure_celltypes_in_table(pseudosegmented)

        print(f"Pseudosegmenting: {base_name}")
        apply_pseudosegmentation(pseudosegmented)
        ensure_celltypes_in_table(pseudosegmented)
        map_celltypes_to_transcripts(pseudosegmented)

        print(f"Running SegTraQ: {pseudosegmented_name}")
        pseudosegmented, pseudosegmented_st = analyze_and_write(
            pseudosegmented,
            pseudosegmented_name,
            output_dir,
            markers,
        )
        sdata_dict[pseudosegmented_name] = pseudosegmented
        segtraq_dict[pseudosegmented_name] = pseudosegmented_st

        # Branch 2: transcript-informed convex-hull segmentation.
        adjusted_name = f"{base_name}_adjusted"
        adjusted = sd.read_zarr(raw_path)
        ensure_celltypes_in_table(adjusted)
        map_celltypes_to_transcripts(adjusted)

        print(f"Building transcript-informed shapes: {base_name}")
        apply_transcript_informed_segmentation(adjusted)

        print(f"Running SegTraQ: {adjusted_name}")
        adjusted, adjusted_st = analyze_and_write(
            adjusted,
            adjusted_name,
            output_dir,
            markers,
        )
        sdata_dict[adjusted_name] = adjusted
        segtraq_dict[adjusted_name] = adjusted_st

    return sdata_dict, segtraq_dict

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Simulate baseline and equal-per-cell-type leakage levels, compare "
            "polygon-based pseudosegmentation with transcript-informed convex-hull "
            "segmentation, and run SegTraQ."
        )
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for raw and SegTraQ-evaluated Zarr outputs.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sdata_dict, _ = run_sweep(args.output_dir, seed=args.seed)
    print("\nFinished experiments:")
    for name in sdata_dict:
        print(f"  - {name}")


if __name__ == "__main__":
    main()