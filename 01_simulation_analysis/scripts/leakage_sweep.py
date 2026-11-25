#!/usr/bin/env python3
"""Simulate sender-to-receiver leakage and evaluate it with SegTraQ.

Writes one analyzed SpatialData object per leakage probability to
``<output_dir>/sdata_leakage_<p>.zarr`` and a ``manifest.csv`` listing them.
"""

from __future__ import annotations

import argparse
import copy
import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from spatialdata.models import PointsModel, TableModel

from STpuppeteer.simulation import (
    SimulationConfig,
    SpotlessSimulator,
    make_celltype_specs,
    make_gene_programs,
    MorphologySpec
)

import segtraq


SEED = 42
LEAKAGE_VALUES = (0.0, 0.2, 0.4, 0.6)
LEAKAGE_DISTANCE = 0.25
CELL_TYPES = ["sender", "receiver"]

CELLS_KEY = "cells"
NUCLEI_KEY = "nuclei"
POINTS_KEY = "transcripts"
TABLE_KEY = "counts"
CELL_ID_KEY = "cell_id"
TABLE_CELL_ID_KEY = "instance_id"
GENE_KEY = "feature_name"
CELLTYPE_KEY = "celltype"


def annotate_sender_neighbors(
    sdata,
    shapes_key=CELLS_KEY,
    table_key=TABLE_KEY,
    cell_id_key=TABLE_CELL_ID_KEY,
    celltype_key=CELLTYPE_KEY,
    output_key="sender_neighbor_status",
):
    """Label receivers according to whether they touch a sender cell."""
    shapes = sdata.shapes[shapes_key].copy()
    obs = sdata.tables[table_key].obs

    receivers = shapes.loc[shapes[celltype_key].eq("receiver"), ["geometry"]]
    senders = shapes.loc[shapes[celltype_key].eq("sender"), ["geometry"]]

    pairs = gpd.sjoin(
        receivers,
        senders,
        how="left",
        predicate="intersects",
    )
    receiver_ids_with_sender = set(
        pairs.index[pairs["index_right"].notna()].astype(str)
    )

    status = pd.Series("sender", index=obs.index, dtype="object")
    is_receiver = obs[celltype_key].eq("receiver")
    status.loc[is_receiver] = np.where(
        obs.loc[is_receiver, cell_id_key].astype(str).isin(receiver_ids_with_sender),
        "neighbors sender",
        "does not neighbor sender",
    )

    categories = ["neighbors sender", "does not neighbor sender", "sender"]
    obs[output_key] = pd.Categorical(status, categories=categories)

    status_by_id = (
        obs.assign(_id=obs[cell_id_key].astype(str))
        .set_index("_id")[output_key]
    )
    shapes[output_key] = shapes.index.astype(str).map(status_by_id)
    sdata.shapes[shapes_key] = shapes

    return sdata


def get_shapes(sdata) -> gpd.GeoDataFrame:
    shapes = sdata.shapes[CELLS_KEY].copy()
    shapes[CELL_ID_KEY] = shapes.index.astype(str)
    return shapes


def get_transcripts(sdata) -> pd.DataFrame:
    return sdata.points[POINTS_KEY].compute().copy()


def assign_transcripts_by_geometry(
    transcripts: pd.DataFrame,
    shapes: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Assign each transcript to the first cell polygon containing it."""
    tx = transcripts.copy().reset_index(drop=True)
    shapes = shapes.copy()

    tx_points = gpd.GeoDataFrame(
        tx.drop(
            columns=[CELL_ID_KEY, "geometry"],
            errors="ignore",
        ).reset_index(names="_tx_index"),
        geometry=gpd.points_from_xy(tx["x"], tx["y"]),
        crs=shapes.crs,
    )

    joined = gpd.sjoin(
        tx_points,
        shapes[[CELL_ID_KEY, "geometry"]],
        how="left",
        predicate="within",
    )

    # If polygons overlap, retain the first match.
    assignment = (
        joined.drop_duplicates("_tx_index")
        .set_index("_tx_index")[CELL_ID_KEY]
        .reindex(range(len(tx)))
    )

    tx[CELL_ID_KEY] = assignment.astype("string").to_numpy()

    return tx


def rebuild_count_table(
    transcripts: pd.DataFrame,
    shapes: gpd.GeoDataFrame,
    original_table: AnnData,
) -> AnnData:
    """Rebuild the cell-by-gene matrix after geometric reassignment."""
    cell_ids = shapes[CELL_ID_KEY].astype(str).tolist()
    gene_names = original_table.var_names.astype(str).tolist()

    assigned = transcripts.loc[
        transcripts[CELL_ID_KEY].notna(), [CELL_ID_KEY, GENE_KEY]
    ].copy()
    assigned[CELL_ID_KEY] = assigned[CELL_ID_KEY].astype(str)
    assigned[GENE_KEY] = assigned[GENE_KEY].astype(str)

    row = pd.Categorical(assigned[CELL_ID_KEY], categories=cell_ids).codes
    col = pd.Categorical(assigned[GENE_KEY], categories=gene_names).codes
    valid = (row >= 0) & (col >= 0)

    counts = sp.csr_matrix(
        (np.ones(valid.sum(), dtype=np.int32), (row[valid], col[valid])),
        shape=(len(cell_ids), len(gene_names)),
    )

    obs = shapes.set_index(CELL_ID_KEY)[[CELLTYPE_KEY]].copy()
    obs.index = obs.index.astype(str)
    obs.index.name = TABLE_CELL_ID_KEY
    obs[TABLE_CELL_ID_KEY] = obs.index
    obs["region"] = CELLS_KEY

    table = AnnData(X=counts, obs=obs, var=original_table.var.copy())
    return TableModel.parse(
        table,
        region=CELLS_KEY,
        region_key="region",
        instance_key=TABLE_CELL_ID_KEY,
    )


def pseudo_segmentation(sdata):
    """Reassign transcripts using cell polygons and rebuild the count matrix."""
    shapes = get_shapes(sdata)
    transcripts = assign_transcripts_by_geometry(get_transcripts(sdata), shapes)

    transform = copy.deepcopy(sdata.points[POINTS_KEY].attrs.get("transform"))
    sdata.points[POINTS_KEY] = PointsModel.parse(transcripts)
    if transform is not None:
        sdata.points[POINTS_KEY].attrs["transform"] = transform

    sdata.tables[TABLE_KEY] = rebuild_count_table(
        transcripts,
        shapes,
        sdata.tables[TABLE_KEY],
    )
    return sdata


def markers_from_sim(var: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    """Use the two simulated cell-type programs as positive/negative markers."""
    markers = {}
    for celltype in CELL_TYPES:
        own = var[f"{celltype}_exp_loading"]
        other = var[f"{CELL_TYPES[1 - CELL_TYPES.index(celltype)]}_exp_loading"]
        markers[celltype] = {
            "positive": var.index[(own > 0) & (other == 0)].astype(str).tolist(),
            "negative": var.index[(other > 0) & (own == 0)].astype(str).tolist(),
        }
    return markers


def run_segtraq(sdata, adata_ref, markers):
    st = segtraq.SegTraQ(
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
        filter_kwargs={"min_qv": None}, #we deliberately leave the hk_genes in to introduce shared zeros between regions (more realistic)
    )


    st.run_baseline()
    st.run_clustering_stability(
        adata_ref=adata_ref,
        ref_cell_type=CELLTYPE_KEY,
        purity_kwargs={"resolution": 0.05},
        ari_kwargs={"resolution": 0.05},
    )
    st.run_region_similarity(     
        similarity_nucleus_cell_kwargs={"n_permutations": 1000},
        similarity_nucleus_cytoplasm_kwargs={"n_permutations": 1000},
        border_admixture_score_kwargs={"n_permutations": 1000}
        )
    st.run_supervised(
        adata_ref=adata_ref,
        ref_cell_type=CELLTYPE_KEY,
        markers=markers,
        run_rctd=True
    )
    st.run_point_statistics()

    return st


def simulate_leakage(leakage, output_dir: Path, seed=SEED, adata_ref=None):
    activation_matrix = np.array([[2.1, 0.0, 0.5], 
                                  [0.0, 0.7, 0.5]])
    
    programs, gene_names = make_gene_programs(
        n_programs=2,
        n_genes_per_program=50,
        n_hk_genes=200,
        hk_loading = 0.5,
        overlap=0, #makes the gene programs themselves disjoint
        seed=seed,
    )
    specs = make_celltype_specs(
        cell_types=CELL_TYPES,
        proportions=[0.5, 0.5],
        program_names=[p.name for p in programs],
        variability_fraction=np.zeros((len(CELL_TYPES), 1)),
        drift=0, # makes each cell type activate only its assigned primary program
        activation_matrix=activation_matrix,
        seed=seed,
    )
    config = SimulationConfig(
        programs=programs,
        gene_names=gene_names,
        cell_type_specs=specs,
        n_cells=500,
        canvas_size=170,
        continuity=0.7,
        fuzziness=0.2,
        expression_baseline=0, # baseline expression of foreign marker
        overdispersion_cv=1e-6,
        overdispersion_exponent=0.0,
        leakage_by_celltype=[leakage, 0],
        leak_dist_factor=LEAKAGE_DISTANCE,
        default_morphology=MorphologySpec(
            expansion_ratio=2.5,
        ),
        seed=seed,
    )

    simulator = SpotlessSimulator(config)
    simulator.run_full_simulation()

    # Unprocessed simulation; removed once the analyzed object is written.
    raw_path = output_dir / f"_temporary_leakage_{leakage:.1f}.zarr"
    sdata = simulator.save_spatialdata(raw_path, overwrite=True)

    sdata = pseudo_segmentation(sdata)
    sdata = annotate_sender_neighbors(sdata)

    # Preserve raw baseline counts before SegTraQ processes the object.
    if adata_ref is None:
        if not np.isclose(leakage, 0.0):
            raise ValueError("Run leakage 0.0 first to create the reference.")
        adata_ref = sdata.tables[TABLE_KEY].copy()

    markers = markers_from_sim(sdata.tables[TABLE_KEY].var)
    st = run_segtraq(sdata, adata_ref, markers)

    output_path = output_dir / f"sdata_leakage_{leakage:.1f}.zarr"
    st.sdata.write(output_path, overwrite=True)
    shutil.rmtree(raw_path)
    return st, adata_ref


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    adata_ref = None
    manifest_rows = []

    for leakage in LEAKAGE_VALUES:
        print(f"\nLeakage = {leakage:.1f}")
        st, adata_ref = simulate_leakage(
            leakage,
            args.output_dir,
            seed=args.seed,
            adata_ref=adata_ref,
        )
        table = st.sdata.tables[TABLE_KEY]
        manifest_rows.append(
            {
                "experiment": f"leakage_{leakage:.1f}",
                "path": str(args.output_dir / f"sdata_leakage_{leakage:.1f}.zarr"),
                "n_cells": table.n_obs,
                "n_genes": table.n_vars,
            }
        )

    # Written last: Snakemake uses this file as the completion sentinel.
    pd.DataFrame(manifest_rows).to_csv(args.output_dir / "manifest.csv", index=False)


if __name__ == "__main__":
    main()
