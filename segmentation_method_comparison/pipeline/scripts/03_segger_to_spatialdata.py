from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from anndata import AnnData


def main(
    xenium_dir: str | Path,
    segger_parquet: str | Path,
    output_zarr: str | Path,
    cell_id_col: str = "segger_cell_id",
):
    xenium_dir = Path(xenium_dir)
    segger_parquet = Path(segger_parquet)
    output_zarr = Path(output_zarr)

    # ── 1. Read raw Xenium into SpatialData ──────────────────────────────
    print(f"Reading Xenium data from {xenium_dir} ...")
    from spatialdata_io import xenium as read_xenium

    sdata = read_xenium(xenium_dir, cells_as_circles=False)
    print(f"  Xenium SpatialData loaded:")
    print(f"    Points:  {list(sdata.points.keys())}")
    print(f"    Shapes:  {list(sdata.shapes.keys())}")
    print(f"    Images:  {list(sdata.images.keys())}")
    print(f"    Labels:  {list(sdata.labels.keys())}")
    print(f"    Tables:  {list(sdata.tables.keys())}")

    # ── 2. Read segger annotated transcripts ─────────────────────────────
    print(f"\nReading segger transcripts from {segger_parquet} ...")
    seg_df = pd.read_parquet(segger_parquet)
    print(f"  Total transcripts: {len(seg_df):,}")
    print(f"  Columns: {list(seg_df.columns)}")

    # Ensure cell_id_col is string type for consistent comparison
    seg_df[cell_id_col] = seg_df[cell_id_col].astype(str)

    # ── 3. Replace transcripts with segger-annotated version ─────────────
    print("\nBuilding points element from segger transcripts ...")
    from spatialdata.models import PointsModel
    import dask.dataframe as dd
    
    # merging the segger df to the xenium df to recover transcript positions
    xenium_tx_df = sdata.points['transcripts'].compute()
    # resetting the index (important for matching)
    xenium_tx_df.reset_index(inplace=True)
    # the result will already exclude control transcripts
    seg_df = pd.merge(xenium_tx_df, seg_df, left_index=True, right_on='row_index')
    x_col = "x"
    y_col = "y"
    z_col = "z"

    tx_dask = dd.from_pandas(seg_df, npartitions=max(1, len(seg_df) // 2_000_000))

    reference_shape = "nucleus_boundaries"
    if reference_shape in sdata.shapes:
        from spatialdata.transformations import get_transformation
        global_tf = get_transformation(sdata.shapes[reference_shape], "global")
        print(f"  Inheriting transformation from '{reference_shape}' for points: {global_tf}")
        points = PointsModel.parse(
            tx_dask,
            coordinates={"x": x_col, "y": y_col, "z": z_col},
            transformations={"global": global_tf},
        )
    else:
        print(f"  WARNING: '{reference_shape}' not found; points will use Identity transform.")
        points = PointsModel.parse(
            tx_dask,
            coordinates={"x": x_col, "y": y_col, "z": z_col},
        )

    del sdata.points["transcripts"]
    sdata.points["transcripts"] = points
    print(f"  Replaced transcripts element ({len(seg_df):,} transcripts)")
    print(f"  Columns in points: {list(seg_df.columns)}")

    # ── 4. Build cell x gene count table ─────────────────────────────────
    print("\nBuilding cell x gene count table ...")

    xenium_table_key = "table"
    if xenium_table_key in sdata.tables:
        del sdata.tables[xenium_table_key]
        print(f"  Removed old Xenium table '{xenium_table_key}'")

    # Filter out background transcripts (unassigned, cell_id == None)
    n_before = len(seg_df)
    seg_df = seg_df[seg_df[cell_id_col].notna() & (seg_df[cell_id_col] != "None")]
    print(f"  Dropped {n_before - len(seg_df):,} background transcripts, {len(seg_df):,} remaining")

    feature_col = "feature_name"

    # Identify per-cell metadata columns from segger:
    # exclude transcript-level columns (coords, gene, row_index) and the cell id itself
    transcript_level_cols = {x_col, y_col, feature_col, "row_index", cell_id_col}
    # A column is cell-level if it has one unique value per cell
    cell_meta_cols = [
        c for c in seg_df.columns
        if c not in transcript_level_cols
        and seg_df.groupby(cell_id_col)[c].nunique().max() == 1
    ]
    print(f"  Cell-level metadata columns: {cell_meta_cols}")

    cells = sorted(seg_df[cell_id_col].unique())
    genes = sorted(seg_df[feature_col].unique())
    cell_to_idx = {c: i for i, c in enumerate(cells)}
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    rows = seg_df[cell_id_col].map(cell_to_idx).values
    cols = seg_df[feature_col].map(gene_to_idx).values
    data = np.ones(len(rows), dtype=np.float32)
    X = csr_matrix((data, (rows, cols)), shape=(len(cells), len(genes)))

    # Build obs with cell_id as a column and cell-level metadata
    cell_meta = (
        seg_df.groupby(cell_id_col)[cell_meta_cols]
        .first()
        .reindex(cells)
    ) if cell_meta_cols else pd.DataFrame(index=cells)

    obs = pd.DataFrame(index=pd.Index(cells, name=cell_id_col))
    obs[cell_id_col] = cells  # explicit column in addition to index
    obs = obs.join(cell_meta)

    adata = AnnData(
        X=X,
        obs=obs,
        var=pd.DataFrame(index=pd.Index(genes, name=feature_col)),
    )

    # Add cell centroids
    centroids = (
        seg_df.groupby(cell_id_col)[[x_col, y_col]]
        .mean()
        .reindex(cells)
    )
    adata.obsm["spatial"] = centroids.values
    adata.obs["x_centroid"] = centroids[x_col].values
    adata.obs["y_centroid"] = centroids[y_col].values
    
    adata.obs["region"] = "cell_boundaries"
    adata.obs["region"] = adata.obs["region"].astype("category")
    adata.uns['spatialdata_attrs'] = {'region': 'cell_boundaries', 'region_key': 'region', 'instance_key': 'segger_cell_id'}

    print(f"  AnnData: {adata.shape[0]:,} cells x {adata.shape[1]:,} genes")
    print(f"  Total counts: {int(X.sum()):,}")
    print(f"  obs columns: {list(adata.obs.columns)}")

    # Add to SpatialData
    sdata.tables["table"] = adata
    print("  Added table to SpatialData")

    # ── 4b. Build Segger cell boundary polygons ──────────────────────────
    print("\nBuilding Segger cell boundary polygons ...")
    import geopandas as gpd
    import shapely
    from shapely.geometry import MultiPoint, LineString, Point
    from spatialdata.models import ShapesModel
    from spatialdata.transformations import get_transformation, set_transformation

    def _points_to_polygon(coords, concave_ratio=0.6, min_buffer=0.5):
        """Concave hull with fallbacks for degenerate cases."""
        if len(coords) == 1:
            return Point(coords[0]).buffer(min_buffer)
        if len(coords) == 2:
            return LineString(coords).buffer(min_buffer)
        mp = MultiPoint(coords)
        concave_fn = getattr(shapely, "concave_hull", None)
        if concave_fn is not None:
            try:
                geom = concave_fn(mp, ratio=concave_ratio)
            except Exception:
                geom = mp.convex_hull
        else:
            geom = mp.convex_hull
        # Fix degenerate cases (collinear points → LineString, etc.)
        if geom.is_empty or not isinstance(geom, shapely.geometry.Polygon):
            geom = mp.convex_hull.buffer(min_buffer)
        if not geom.is_valid:
            geom = geom.buffer(0)
        return geom

    records = []
    geoms = []
    for cid, grp in seg_df.groupby(cell_id_col):
        coords = grp[[x_col, y_col]].to_numpy()
        geoms.append(_points_to_polygon(coords))
        records.append({cell_id_col: cid, "n_transcripts": len(coords)})

    segger_gdf = gpd.GeoDataFrame(records, geometry=geoms)
    segger_gdf.index = segger_gdf[cell_id_col]
    segger_gdf.index.name = cell_id_col

    # FIX: inherit the same 'global' transformation as nucleus_boundaries so that
    # cell_boundaries lands in the same coordinate space and survives bounding_box_query.
    # nucleus_boundaries is written by spatialdata_io with a Scale transform (pixel → µm);
    # cell_boundaries polygons are built from transcript coordinates which are already in
    # that same scaled space, so applying the identical transform is correct.
    reference_shape = "nucleus_boundaries"
    if reference_shape in sdata.shapes:
        global_tf = get_transformation(sdata.shapes[reference_shape], "global")
        print(f"  Inheriting transformation from '{reference_shape}': {global_tf}")
        segger_shapes = ShapesModel.parse(segger_gdf, transformations={"global": global_tf})
    else:
        print(f"  WARNING: '{reference_shape}' not found; falling back to Identity transform.")
        print(f"  cell_boundaries may not align with other elements in 'global' coordinates.")
        segger_shapes = ShapesModel.parse(segger_gdf)

    sdata.shapes["cell_boundaries"] = segger_shapes
    print(f"  Added cell_boundaries: {len(segger_gdf):,} polygons")

    # ── 5. Write to Zarr ─────────────────────────────────────────────────
    print(f"\nWriting SpatialData to {output_zarr} ...")
    if output_zarr.exists():
        import shutil
        shutil.rmtree(output_zarr)
    sdata.write(output_zarr)
    print("  Done!")

    # ── 6. Verify ────────────────────────────────────────────────────────
    print("\n── Verification ──")
    import spatialdata as sd
    sdata2 = sd.read_zarr(output_zarr)
    print(f"  Points:  {list(sdata2.points.keys())}")
    print(f"  Shapes:  {list(sdata2.shapes.keys())}")
    print(f"  Images:  {list(sdata2.images.keys())}")
    print(f"  Labels:  {list(sdata2.labels.keys())}")
    print(f"  Tables:  {list(sdata2.tables.keys())}")

    # Check segger columns are present
    tx_check = sdata2.points["transcripts"].head(5)
    print(f"  Transcript columns: {list(tx_check.columns)}")
    assert cell_id_col in tx_check.columns, f"{cell_id_col} missing from transcripts!"
    print(f"  segger_cell_id present: OK")

    # Check table
    tab = sdata2.tables["table"]
    print(f"  table: {tab.shape[0]:,} cells x {tab.shape[1]:,} genes")
    assert tab.shape[0] > 0, "Empty table!"
    print(f"  Spatial coords in obsm: {'spatial' in tab.obsm}")

    # Check segger cell boundaries
    assert "cell_boundaries" in sdata2.shapes, \
        "cell_boundaries missing from shapes!"
    seg_bd = sdata2.shapes["cell_boundaries"]
    print(f"  cell_boundaries: {len(seg_bd):,} polygons")
    assert len(seg_bd) == tab.shape[0], (
        f"Shape count ({len(seg_bd)}) != table cell count ({tab.shape[0]})"
    )
    print(f"  Boundary count matches table: OK")

    # Verify both shape elements share the same transformation
    tf_cell = get_transformation(sdata2.shapes["cell_boundaries"], "global")
    tf_nucleus = get_transformation(sdata2.shapes["nucleus_boundaries"], "global")
    print(f"  cell_boundaries transform:    {tf_cell}")
    print(f"  nucleus_boundaries transform: {tf_nucleus}")

    print(f"\nOutput: {output_zarr}")
    print("All checks passed!")


if __name__ == "__main__":
    main(
        xenium_dir=snakemake.params.xenium_dir,
        segger_parquet=snakemake.input.segger_parquet,
        output_zarr=snakemake.output.zarr,
    )