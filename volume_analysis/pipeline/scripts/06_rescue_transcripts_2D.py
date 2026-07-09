import spatialdata as sd
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from anndata import AnnData
import scipy.sparse as sp

sdata_2d = sd.read_zarr(snakemake.input.sdata_2d)
sdata_3d = sd.read_zarr(snakemake.input.sdata_3d)

def _get_genes(
    adata: AnnData,
    gene_key: str | None = None,
) -> pd.Index:
    if gene_key is None:
        genes = pd.Index(adata.var_names)
    else:
        if gene_key not in adata.var.columns:
            raise KeyError(f"'{gene_key}' not found in `adata.var`.")
        genes = pd.Index(adata.var[gene_key].values)

    if genes.duplicated().any():
        raise ValueError("Gene identifiers are not unique.")

    return genes

def _is_background(series: pd.Series, background_id):
    if pd.isna(background_id):
        is_background = series.isna()
    else:
        is_background = series == background_id

    return is_background

def _recompute_expression_matrix(
    sdata,
    points_key: str = "transcripts",
    tables_key: str = "table",
    tables_cell_id_key: str = "cell_id",
    tables_gene_key: str | None = None,
    points_gene_key: str = "feature_name",
    points_cell_id_key: str = "cell_id",
    points_background_id: str | int | None = "UNASSIGNED",
):
    transcripts = sdata.points[points_key].compute()

    transcripts = transcripts[~_is_background(transcripts[points_cell_id_key], points_background_id)]

    expression_matrix_from_transcripts = (
        transcripts.groupby([points_cell_id_key, points_gene_key], observed=True).size().unstack(fill_value=0)
    )

    adata = sdata.tables[tables_key]
    genes = _get_genes(adata, tables_gene_key)

    expression_matrix_from_transcripts = expression_matrix_from_transcripts.reindex(
        index=adata.obs[tables_cell_id_key],
        columns=genes,
        fill_value=0,
    )
    return expression_matrix_from_transcripts

def reassign_3d_rescued_transcripts_to_2d_polygons(sdata_2d, sdata_3d):
    """
    Reassign transcripts that are assigned in 3D but background in 2D
    to the 2D cell polygon they spatially overlap with.
    """
    tx_2d = sdata_2d.points["transcripts"]
    tx_3d = sdata_3d.points["transcripts"]

    tx_2d = tx_2d.compute() if hasattr(tx_2d, "compute") else tx_2d
    tx_3d = tx_3d.compute() if hasattr(tx_3d, "compute") else tx_3d

    tx_2d = tx_2d.reset_index(drop=True).copy()
    tx_3d = tx_3d.reset_index(drop=True).copy()

    # identify transcripts background in 2D and foreground in 3D
    assigned_3d = ~tx_3d["background"].astype(bool)
    bg_2d = tx_2d["background"].astype(bool)

    rescued_ids = set(tx_3d.loc[assigned_3d, "transcript_id"]).intersection(
        set(tx_2d.loc[bg_2d, "transcript_id"])
    )

    rescued_2d = tx_2d[tx_2d["transcript_id"].isin(rescued_ids)].copy()

    # assign rescued transcript to overlapping 2D polygon
    rescued_gdf = gpd.GeoDataFrame(
        rescued_2d,
        geometry=gpd.points_from_xy(
            rescued_2d["x"],
            rescued_2d["y"],
        ),
        crs=None,
    )

    shapes = sdata_2d.shapes["cell_boundaries"]
    shapes = shapes.compute() if hasattr(shapes, "compute") else shapes
    shapes = shapes.copy()

    shapes.reset_index(drop=False, inplace=True)
    shapes = shapes[["cell", "geometry"]].copy()

    joined = gpd.sjoin(
        rescued_gdf,
        shapes,
        how="left",
        predicate="within",
    )

    joined = joined[~joined.index.duplicated(keep="first")]
    joined = joined.dropna(subset=["cell"])

    print(f"Rescued transcripts overlapping 2D polygons: {len(joined):,}")

    # update 2D transcript assignments
    reassignment = joined["cell"]

    tx_2d.loc[reassignment.index, "assignment"] = reassignment.values
    tx_2d.loc[reassignment.index, "background"] = False

    # store flag
    tx_2d["rescued_from_3d"] = False
    tx_2d.loc[reassignment.index, "rescued_from_3d"] = True

    sdata_transformation = sdata_2d.points["transcripts"].attrs["transform"]

    sdata_2d.points["transcripts"] = sd.models.PointsModel.parse(tx_2d)
    sdata_2d.points["transcripts"].attrs["transform"] = sdata_transformation

    expression_matrix = _recompute_expression_matrix(
        sdata_2d,
        tables_cell_id_key="cell",
        points_gene_key="gene",
        points_cell_id_key="assignment",
        points_background_id=None,
    )

    sdata_2d.tables["table"].X = sp.csr_matrix(expression_matrix.values)

    return sdata_2d

sdata_2d = reassign_3d_rescued_transcripts_to_2d_polygons(
    sdata_2d=sdata_2d,
    sdata_3d=sdata_3d,
)

sdata_2d.write(snakemake.output.sdata_reassigned, overwrite=True)