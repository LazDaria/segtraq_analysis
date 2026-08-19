from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import anndata as ad
import spatialdata as sd
import geopandas as gpd


def load_segger(
    segger_output_dir: Path,
    xenium_outs_dir: Path,
    output_path: Path,
) -> sd.SpatialData:
    """Build SpatialData from Segger graph neural network outputs.

    Segger produces ``segger_segmentation.parquet`` (transcript-to-cell
    assignments keyed by ``row_index``), ``segger_anndata.h5ad`` (count matrix),
    and ``cell_boundaries.parquet`` (GeoParquet polygons, written by
    ``runners.segger``'s ``segger export boundaries --method delaunay`` —
    pruned Delaunay outline rather than plain convex hull, per dpeerlab/segger#70).
    """
    seg_df = pd.read_parquet(segger_output_dir / "segger_segmentation.parquet")
    adata = ad.read_h5ad(segger_output_dir / "segger_anndata.h5ad")

    # Recover coordinates/genes/qv from the exact transcripts file Segger
    # consumed — prefer the cropped Xenium dir beside the Segger output.
    cropped_xenium = segger_output_dir / "xenium_cropped"
    tx_source = cropped_xenium if cropped_xenium.exists() else xenium_outs_dir
    tx = pd.read_parquet(tx_source / "transcripts.parquet")

    # row_index is a 0-based POSITION into the input file, not the pandas index.
    cols = ["x_location", "y_location", "feature_name"]
    if "qv" in tx.columns:
        cols.append("qv")
    if "z_location" in tx.columns:
        cols.append("z_location")
    tx_coords = tx[cols].copy()
    tx_coords["row_index"] = range(len(tx_coords))
    seg_df = seg_df.merge(tx_coords, on="row_index", how="left")
    if seg_df[["x_location", "y_location"]].isna().all(axis=None):
        raise ValueError(
            "Segger row_index did not align with any transcript in "
            f"{tx_source} — the wrong transcripts file was used."
        )
    seg_df = seg_df.rename(columns={
        "segger_cell_id": "cell_id",
        "x_location": "x",
        "y_location": "y",
        "z_location": "z",
    })

    # Demote assigned-but-below-threshold transcripts to unassigned: segger's
    # own outputs (anndata, cell_boundaries export) only count a transcript as
    # assigned when segger_similarity >= similarity_threshold. Reading
    # segger_segmentation.parquet raw skips that check, so apply it here to
    # match segger's own definition of "assigned".
    if {"segger_similarity", "similarity_threshold"} <= set(seg_df.columns):
        below_threshold = seg_df["segger_similarity"] < seg_df["similarity_threshold"]
        seg_df.loc[below_threshold, "cell_id"] = np.nan

    # Segger drops most unassigned transcripts from segger_segmentation.parquet
    # entirely (rather than null-assigning), which would understate
    # perc_unassigned_transcripts if not recovered — add back any input
    # transcript missing from seg_df with a null cell_id.
    #
    # `segger export --include-all-transcripts` doesn't help: it only removes
    # export's threshold filter on already-assigned rows, not this exclusion —
    # so `segger export transcripts` isn't used here either.
    assigned_rows = set(seg_df["row_index"].tolist())
    missing = tx_coords[~tx_coords["row_index"].isin(assigned_rows)].copy()
    if len(missing):
        missing = missing.rename(columns={
            "x_location": "x", "y_location": "y", "z_location": "z",
        })
        missing["cell_id"] = np.nan
        seg_df = pd.concat([seg_df, missing], ignore_index=True)

    # Cell boundaries: segger's own Delaunay-outline export, indexed/columned
    # by cell_id (str). Cells with <3 unique transcript coords are degenerate
    # and dropped by segger itself.
    gdf = gpd.read_parquet(segger_output_dir / "cell_boundaries.parquet")
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    gdf.index = gdf["cell_id"].values
    gdf.index.name = "cell_id"

    # Link AnnData table to cell boundaries via region/instance keys.
    adata.obs["region"] = "cell_boundaries"
    adata.obs["cell_id"] = adata.obs.index.astype(str)

    # Lift any per-transcript column constant within a cell (e.g. segger's own
    # segger_similarity) into obs as cell-level metadata — generic, survives
    # segger schema changes.
    assigned = seg_df[seg_df["cell_id"].notna()]
    exclude = {"x", "y", "z", "feature_name", "row_index", "cell_id", "qv"}
    candidate_cols = [c for c in assigned.columns if c not in exclude]
    cell_meta_cols = [
        c for c in candidate_cols if assigned.groupby("cell_id")[c].nunique(dropna=False).max() == 1
    ]
    if cell_meta_cols:
        cell_meta = assigned.groupby("cell_id")[cell_meta_cols].first()
        adata.obs = adata.obs.join(cell_meta, on="cell_id")

    # Intersect on cell_id: a cell missing its boundary (or vice versa) can't
    # be scored by any shape-based metric, so drop the orphan.
    common_ids = set(adata.obs["cell_id"]) & set(gdf["cell_id"])
    adata = adata[adata.obs["cell_id"].isin(common_ids)].copy()
    gdf = gdf[gdf["cell_id"].isin(common_ids)]

    cell_boundaries = ShapesModel.parse(
        gdf[["geometry", "cell_id"]],
        transformations={"global": Identity()},
    )
    table = TableModel.parse(
        adata, region="cell_boundaries", region_key="region", instance_key="cell_id"
    )

    # Transcript points (includes cell_id + qv/z where available).
    point_cols = ["x", "y", "feature_name", "cell_id"]
    if "qv" in seg_df.columns:
        point_cols.append("qv")
    has_z = "z" in seg_df.columns
    if has_z:
        point_cols.append("z")
    points_df = seg_df[point_cols].copy()
    points_ddf = dd.from_pandas(points_df, npartitions=4)
    coordinates = {"x": "x", "y": "y"}
    if has_z:
        coordinates["z"] = "z"
    points = PointsModel.parse(
        points_ddf,
        coordinates=coordinates,
        feature_key="feature_name",
        transformations={"global": Identity()},
    )

    # Morphology image + nucleus boundaries are optional; borrow from Xenium
    # only if cheaply available (DAPI-derived, unaffected by re-assignment).
    # Without nucleus_boundaries, the nucleus metrics can't run for this method.
    images = {}
    shapes = {"cell_boundaries": cell_boundaries}
    try:
        import spatialdata_io
        xenium_sdata = spatialdata_io.xenium(
            xenium_outs_dir, cells_as_circles=False, cells_labels=False, nucleus_labels=False,
            morphology_mip=False,
        )
        if "morphology_focus" in xenium_sdata.images:
            images["morphology_focus"] = xenium_sdata.images["morphology_focus"]
        if "nucleus_boundaries" in xenium_sdata.shapes:
            shapes["nucleus_boundaries"] = xenium_sdata.shapes["nucleus_boundaries"]
            # Adopt Xenium's transform instead of the Identity() used above,
            # only now that nucleus_boundaries is actually borrowed —
            # match_nuclei_to_cells hard-asserts T_cells == T_nuclei by object
            # equality, and Scale/Identity can never compare equal.
            xenium_transform = get_transformation(xenium_sdata.shapes["cell_boundaries"])
            set_transformation(cell_boundaries, xenium_transform, to_coordinate_system="global")
            set_transformation(points, xenium_transform, to_coordinate_system="global")
    except Exception as exc:  # noqa: BLE001 — both are optional
        print(f"  segger: morphology image/nucleus boundaries unavailable ({exc})")

    sdata = sd.SpatialData(
        **({"images": images} if images else {}),
        points={"transcripts": points},
        shapes=shapes,
        tables={"table": table},
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_sdata(sdata, output_path)
    return sdata


if __name__ == "__main__":
    load_segger(
        segger_output_dir=Path(snakemake.input.segger_dir),
        xenium_outs_dir=Path(snakemake.params.xenium_dir),
        output_path=Path(snakemake.output.zarr),
    )
