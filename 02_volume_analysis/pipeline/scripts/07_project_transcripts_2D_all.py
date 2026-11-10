import spatialdata as sd
import pandas as pd
import geopandas as gpd
from anndata import AnnData
import scipy.sparse as sp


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


def project_2d(sdata_3d):
    """
    Reassign all transcripts using xy overlap with the projected
    3D cell polygons.

    Original 3D assignments/background status are retained in
    assignment_3d and background_3d.
    """
    tx = sdata_3d.points["transcripts"]

    tx = tx.compute() if hasattr(tx, "compute") else tx
    tx = tx.reset_index(drop=True).copy()
    tx["_row_id"] = tx.index

    # Keep original 3D status for reporting
    assigned_3d = ~tx["background"].astype(bool)

    # ALL transcripts are candidates for projected 2D assignment
    candidates = tx[
        ["_row_id", "x", "y"]
    ].copy()

    candidates = gpd.GeoDataFrame(
        candidates,
        geometry=gpd.points_from_xy(
            candidates["x"],
            candidates["y"],
        ),
        crs=None,
    )

    shapes = sdata_3d.shapes["cell_boundaries"]
    shapes = shapes.compute() if hasattr(shapes, "compute") else shapes
    shapes = shapes.copy().reset_index(drop=False)
    shapes = shapes[["cell", "geometry"]]

    joined = gpd.sjoin(
        candidates,
        shapes,
        how="left",
        predicate="within",
    )

    # Keep one polygon if projected polygons overlap
    joined = joined.dropna(subset=["cell"])
    joined = joined.drop_duplicates(subset="_row_id", keep="first")

    row_ids = joined["_row_id"].to_numpy()
    assignments = joined["cell"].values

    # Preserve original 3D assignment/status
    tx["assignment_3d"] = tx["assignment"]
    tx["background_3d"] = tx["background"].astype(bool)

    # Reset assignments before assigning from projected polygons
    tx["assignment"] = pd.Series(
        pd.NA,
        index=tx.index,
        dtype="Int64",
    )
    tx["background"] = True

    tx.loc[row_ids, "assignment"] = assignments
    tx.loc[row_ids, "background"] = False

    print(f"Total transcripts: {len(tx):,}")
    print(f"Foreground transcripts in original 3D: {assigned_3d.sum():,}")
    print(f"Assigned by projected 2D polygons: {len(row_ids):,}")
    print(
        f"Unassigned after projected 2D assignment: "
        f"{tx['background'].mean() * 100:.2f}%"
    )

    tx = tx.drop(columns="_row_id")

    print(f'Data type of assignment: {tx["assignment"].dtype}')
    print(f'Shapes cell dtype: {shapes["cell"].dtype}')
    print(f'Table cell dtype: {sdata_3d.tables["table"].obs["cell"].dtype}')

    transformation = sdata_3d.points["transcripts"].attrs["transform"]

    sdata_3d.points["transcripts"] = sd.models.PointsModel.parse(tx)
    sdata_3d.points["transcripts"].attrs["transform"] = transformation

    expression_matrix = _recompute_expression_matrix(
        sdata_3d,
        tables_cell_id_key="cell",
        points_gene_key="gene",
        points_cell_id_key="assignment",
        points_background_id=None,
    )

    sdata_3d.tables["table"].X = sp.csr_matrix(
        expression_matrix.values
    )

    return sdata_3d

sdata_projected_2d = project_2d(sdata_3d)

sdata_projected_2d.write(
    snakemake.output.sdata_projected_2d,
    overwrite=True,
)