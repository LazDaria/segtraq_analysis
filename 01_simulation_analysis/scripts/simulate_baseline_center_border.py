#!/usr/bin/env python3
"""Simulate a leakage-free baseline dataset and export center/border counts."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import spatialdata as sd
from anndata import AnnData

from STpuppeteer.simulation import (
    SimulationConfig,
    SpotlessSimulator,
    make_celltype_specs,
    make_gene_programs,
)


SEED = 42
CELL_TYPES = ("sender", "receiver")
TABLES_KEY = "counts"
TABLES_CELL_ID_KEY = "instance_id"
SHAPES_KEY = "cells"
POINTS_KEY = "transcripts"
POINTS_GENE_KEY = "feature_name"
POINTS_CELL_ID_KEY = "cell_id"
POINTS_BACKGROUND_ID = pd.NA
CELLTYPE_KEY = "celltype"


def _is_background(series: pd.Series, background_id):
    if pd.isna(background_id):
        return series.isna()
    return series == background_id


def _get_genes(
    adata: AnnData,
    gene_key: str | None = None,
) -> pd.Index:
    if gene_key is None:
        genes = pd.Index(adata.var_names)
    else:
        if gene_key not in adata.var.columns:
            raise KeyError(f"{gene_key!r} not found in adata.var.")
        genes = pd.Index(adata.var[gene_key].values)

    if genes.duplicated().any():
        raise ValueError("Gene identifiers are not unique.")

    return genes


def _get_filtered_points_df(
    sdata: sd.SpatialData,
    tables_gene_key: str | None,
    genes: str | list[str] | None,
    cell_type_key: str | None,
    cell_type_query: str | list[str] | None,
    tables_key: str,
    tables_cell_id_key: str,
    points_key: str,
    points_cell_id_key: str,
    points_gene_key: str,
    points_background_id,
) -> pd.DataFrame:
    table = sdata.tables[tables_key]
    points = sdata.points[points_key]

    all_genes = _get_genes(
        adata=table,
        gene_key=tables_gene_key,
    )

    points = points.dropna(subset=[points_gene_key])
    points = points[points[points_gene_key].isin(all_genes)]

    if cell_type_query is not None:
        query_values = (
            [cell_type_query]
            if isinstance(cell_type_query, str)
            else list(cell_type_query)
        )
        adata = table[table.obs[cell_type_key].isin(query_values)]
    else:
        adata = table

    cell_ids = adata.obs[tables_cell_id_key]
    points = points[points[points_cell_id_key].isin(cell_ids)]

    if genes is not None:
        if isinstance(genes, str):
            points = points[points[points_gene_key] == genes]
        else:
            points = points[points[points_gene_key].isin(list(genes))]

    is_background = _is_background(
        points[points_cell_id_key],
        points_background_id,
    )
    points = points.loc[~is_background]

    points = points.compute() if hasattr(points, "compute") else points

    if points.empty:
        raise ValueError("No transcripts found after filtering.")

    return points


def _join_points_regions(
    sdata: sd.SpatialData,
    region_key: str,
    tables_key: str,
    tables_cell_id_key: str,
    points_key: str,
    points_gene_key: str,
    points_cell_id_key: str,
    points_background_id,
    points_x_key: str = "x",
    points_y_key: str = "y",
    genes: str | list[str] | None = None,
    tables_gene_key: str | None = None,
    cell_type_key: str | None = None,
    cell_type_query: str | list[str] | None = None,
    predicate: str = "intersects",
    require_points_region_id_match: bool = True,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    transcripts = _get_filtered_points_df(
        sdata=sdata,
        tables_gene_key=tables_gene_key,
        genes=genes,
        cell_type_key=cell_type_key,
        cell_type_query=cell_type_query,
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_key=points_key,
        points_cell_id_key=points_cell_id_key,
        points_gene_key=points_gene_key,
        points_background_id=points_background_id,
    )

    transcripts = transcripts[
        [
            points_cell_id_key,
            points_gene_key,
            points_x_key,
            points_y_key,
        ]
    ].copy()

    if isinstance(transcripts[points_gene_key].dtype, pd.CategoricalDtype):
        transcripts[points_gene_key] = (
            transcripts[points_gene_key].cat.remove_unused_categories()
        )

    transcripts = transcripts.reset_index(drop=True)
    transcripts["point_id"] = np.arange(len(transcripts), dtype=np.int64)

    points_gdf = gpd.GeoDataFrame(
        transcripts,
        geometry=gpd.points_from_xy(
            transcripts[points_x_key],
            transcripts[points_y_key],
        ),
        crs=sdata.shapes[region_key].crs,
    )[
        [
            "point_id",
            points_cell_id_key,
            points_gene_key,
            "geometry",
        ]
    ]

    region_gdf = sdata.shapes[region_key].copy()
    all_regions = region_gdf.index

    region_gdf.index.name = "region_id"
    region_gdf = region_gdf.reset_index()[["region_id", "geometry"]]

    joined = gpd.sjoin(
        points_gdf,
        region_gdf,
        how="left",
        predicate=predicate,
    ).drop(columns=["index_right"])

    joined = (
        joined.sort_values("point_id")
        .groupby("point_id", observed=True, as_index=False)
        .first()
    )

    if require_points_region_id_match:
        joined = joined[
            joined["region_id"].astype(str)
            == joined[points_cell_id_key].astype(str)
        ]

    all_genes = _get_genes(
        adata=sdata.tables[tables_key],
        gene_key=tables_gene_key,
    )

    counts = (
        joined[["region_id", points_gene_key]]
        .groupby(["region_id", points_gene_key], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=all_regions, columns=all_genes, fill_value=0)
    )

    return joined, counts


def _get_center_and_border_shapes(
    sdata: sd.SpatialData,
    shapes_key: str,
    border_fraction_of_radius: float = 0.2,
    buffer_fraction_of_radius: float = 0.1,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    cells = sdata.shapes[shapes_key].copy()
    id_key = cells.index.name or "cell_id"

    areas = cells.geometry.area.clip(lower=1e-6)
    radii = np.sqrt(areas / np.pi)

    border_distances = radii * border_fraction_of_radius
    center_distances = radii * (
        border_fraction_of_radius + buffer_fraction_of_radius
    )

    center_records = []
    border_records = []

    for cell_id, row in cells.iterrows():
        geometry = row.geometry

        if geometry is None or geometry.is_empty or not geometry.is_valid:
            continue

        inner_after_border = geometry.buffer(
            -border_distances.loc[cell_id]
        )
        center_geometry = geometry.buffer(
            -center_distances.loc[cell_id]
        )

        if inner_after_border.is_empty:
            continue

        border_geometry = geometry.difference(inner_after_border)

        if center_geometry.is_empty or not center_geometry.is_valid:
            center_geometry = None

        if border_geometry.is_empty or not border_geometry.is_valid:
            border_geometry = None

        center_records.append(
            {id_key: cell_id, "geometry": center_geometry}
        )
        border_records.append(
            {id_key: cell_id, "geometry": border_geometry}
        )

    center_gdf = gpd.GeoDataFrame(
        center_records,
        geometry="geometry",
        crs=cells.crs,
    ).set_index(id_key)

    border_gdf = gpd.GeoDataFrame(
        border_records,
        geometry="geometry",
        crs=cells.crs,
    ).set_index(id_key)

    return (
        center_gdf[center_gdf.geometry.notna()],
        border_gdf[border_gdf.geometry.notna()],
    )


def _ensure_center_border_shapes_exist(
    sdata: sd.SpatialData,
    shapes_key: str,
    border_fraction_of_radius: float = 0.2,
    buffer_fraction_of_radius: float = 0.1,
) -> None:
    parameters = {
        "shapes_key": shapes_key,
        "border_fraction_of_radius": border_fraction_of_radius,
        "buffer_fraction_of_radius": buffer_fraction_of_radius,
    }

    if "cell_centers" in sdata.shapes and "cell_borders" in sdata.shapes:
        existing = sdata.shapes["cell_centers"].attrs.get(
            "segtraq_center_border_params"
        )
        if existing == parameters:
            return

    center_gdf, border_gdf = _get_center_and_border_shapes(
        sdata=sdata,
        shapes_key=shapes_key,
        border_fraction_of_radius=border_fraction_of_radius,
        buffer_fraction_of_radius=buffer_fraction_of_radius,
    )

    transformations = sdata.shapes[shapes_key].attrs["transform"]

    sdata.shapes["cell_centers"] = sd.models.ShapesModel.parse(
        center_gdf,
        transformations=transformations,
    )
    sdata.shapes["cell_borders"] = sd.models.ShapesModel.parse(
        border_gdf,
        transformations=transformations,
    )

    sdata.shapes["cell_centers"].attrs[
        "segtraq_center_border_params"
    ] = parameters
    sdata.shapes["cell_borders"].attrs[
        "segtraq_center_border_params"
    ] = parameters


def _get_center_border_counts(
    sdata: sd.SpatialData,
    tables_key: str,
    tables_cell_id_key: str,
    shapes_key: str,
    points_key: str,
    points_gene_key: str,
    points_cell_id_key: str,
    points_background_id,
    tables_gene_key: str | None = None,
    border_fraction_of_radius: float = 0.2,
    buffer_fraction_of_radius: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _ensure_center_border_shapes_exist(
        sdata=sdata,
        shapes_key=shapes_key,
        border_fraction_of_radius=border_fraction_of_radius,
        buffer_fraction_of_radius=buffer_fraction_of_radius,
    )

    center_transcripts, expr_center = _join_points_regions(
        sdata=sdata,
        region_key="cell_centers",
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_key=points_key,
        points_gene_key=points_gene_key,
        points_cell_id_key=points_cell_id_key,
        points_background_id=points_background_id,
        tables_gene_key=tables_gene_key,
        predicate="within",
    )

    border_transcripts, expr_border = _join_points_regions(
        sdata=sdata,
        region_key="cell_borders",
        tables_key=tables_key,
        tables_cell_id_key=tables_cell_id_key,
        points_key=points_key,
        points_gene_key=points_gene_key,
        points_cell_id_key=points_cell_id_key,
        points_background_id=points_background_id,
        tables_gene_key=tables_gene_key,
        predicate="within",
    )

    overlap = set(center_transcripts["point_id"]).intersection(
        border_transcripts["point_id"]
    )
    if overlap:
        warnings.warn(
            f"{len(overlap)} transcripts were counted in both regions.",
            UserWarning,
            stacklevel=2,
        )

    return expr_center, expr_border


def simulate_baseline(output_dir, seed: int = SEED) -> sd.SpatialData:
    programs, gene_names = make_gene_programs(
        n_programs=2,
        n_genes_per_program=50,
        n_hk_genes=50,
        overlap=0,
        seed=seed,
    )

    specs = make_celltype_specs(
        cell_types=list(CELL_TYPES),
        proportions=[0.5, 0.5],
        program_names=[program.name for program in programs],
        alpha=0,
        drift=0,
        seed=seed,
        # remove program-level heterogeneity
        variability_fraction=0.0,
    )

    config = SimulationConfig(
        programs=programs,
        gene_names=gene_names,
        cell_type_specs=specs,
        canvas_size=100,
        n_cells=300,
        continuity=0.6,
        fuzziness=0.2,
        expression_baseline=1e-8,
        # remove NB overdispersion, essentially poisson
        #overdispersion_cv=1e-4,
        #overdispersion_exponent=0.0,
        #overdispersion_jitter=0.0,

        leakage_by_celltype=[0.0, 0.0],
        seed=seed,
    )

    simulator = SpotlessSimulator(config)
    simulator.run_full_simulation()
    sdata = simulator.save_spatialdata(output_dir / "sdata.zarr")
    return sdata


def make_celltype_map(sdata: sd.SpatialData) -> pd.DataFrame:
    shapes = sdata.shapes[SHAPES_KEY].copy()

    if "cell_id" not in shapes.columns:
        shapes["cell_id"] = shapes.index

    if CELLTYPE_KEY not in shapes.columns:
        raise KeyError(
            f"{CELLTYPE_KEY!r} was not found in sdata.shapes[{SHAPES_KEY!r}]."
        )

    return (
        shapes[["cell_id", CELLTYPE_KEY]]
        .drop_duplicates("cell_id")
        .reset_index(drop=True)
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Simulate a leakage-free baseline dataset and export center and "
            "border expression matrices plus a cell-type map."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory in which to save the CSV files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    sdata = simulate_baseline(output_dir)

    expr_center, expr_border = _get_center_border_counts(
        sdata=sdata,
        tables_key=TABLES_KEY,
        tables_cell_id_key=TABLES_CELL_ID_KEY,
        shapes_key=SHAPES_KEY,
        points_key=POINTS_KEY,
        points_gene_key=POINTS_GENE_KEY,
        points_cell_id_key=POINTS_CELL_ID_KEY,
        points_background_id=POINTS_BACKGROUND_ID,
    )

    expr_center.index.name = "cell_id"
    expr_border.index.name = "cell_id"

    expr_center.to_csv(output_dir / "expr_center.csv")
    expr_border.to_csv(output_dir / "expr_border.csv")
    make_celltype_map(sdata).to_csv(
        output_dir / "celltype_map.csv",
        index=False,
    )

    print(f"Saved files to {output_dir.resolve()}")


if __name__ == "__main__":
    main()