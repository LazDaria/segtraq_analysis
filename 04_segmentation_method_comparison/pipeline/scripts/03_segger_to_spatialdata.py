"""Build Segger SpatialData using the prepared Xenium image and nuclei."""
from pathlib import Path

import anndata as ad
import dask.dataframe as dd
import geopandas as gpd
import pandas as pd
import spatialdata as sd
from spatialdata.models import PointsModel, ShapesModel, TableModel
from spatialdata.transformations import get_transformation

xenium_dir = Path(snakemake.input.transcripts).parent
export_dir = Path(snakemake.input.export)
xenium = sd.read_zarr(snakemake.input.xenium_zarr)
transformations = get_transformation(xenium.shapes["cell_boundaries"], get_all=True)


def read_transcripts(path: Path, x="x_location", y="y_location", z="z_location",
                     feature="feature_name", instance="cell_id"):
    tx = dd.read_parquet(path)
    sample = tx[feature].head(1).iloc[0]
    if isinstance(sample, bytes):
        tx[feature] = tx[feature].map_partitions(lambda s: s.str.decode("utf-8"), meta=(feature, str))
    if instance in tx.columns and isinstance(tx[instance].head(1).iloc[0], bytes):
        tx[instance] = tx[instance].map_partitions(lambda s: s.str.decode("utf-8"), meta=(instance, str))
    raw = pd.read_parquet(xenium_dir / "transcripts.parquet", columns=[
        "x_location", "y_location", "feature_name", "z_location", "qv", "transcript_id",
    ]).rename(columns={"x_location": x, "y_location": y, "feature_name": feature, "z_location": z})
    cats = pd.CategoricalDtype(raw[feature].unique())
    predictions = tx.compute()
    predictions = predictions.astype({col: "boolean" for col in predictions.select_dtypes("bool")})
    # Segger drops genes with fewer than 100 transcripts in its nuclear reference profiles.
    # Keep all Xenium rows; missing Segger predictions get null cell IDs (background).
    # TODO - raise issue in Segger github repo to keep raw transcripts and only add assigned ID
    matched = raw.merge(predictions, on=[x, y, feature], how="left", validate="one_to_one")
    # Apply Segger's minimum accepted-transcript count (segger applies this filter only for table, but not shapes and points)
    # probably because segger uses convex hull appraoch and no valid polygons can be generated for too few transcripts
    cell_counts = predictions.loc[predictions["filtered"].fillna(False)].groupby(instance).size()
    matched["cell_passes_min_transcripts"] = matched[instance].isin(
        cell_counts.index[cell_counts >= snakemake.params.min_counts]
    )
    matched["segger_cell_id_filtered"] = matched[instance].where(
        matched["filtered"].fillna(False) & matched["cell_passes_min_transcripts"]
    )
    tx = dd.from_pandas(matched, npartitions=4)
    tx[feature] = tx[feature].astype(cats)
    coords = {"x": x, "y": y}
    if z and z in tx.columns:
        coords["z"] = z
    return PointsModel.parse(
        tx,
        coordinates=coords,
        feature_key=feature,
        instance_key="segger_cell_id_filtered",
        transformations=transformations,
        sort=True,
    )


bd = gpd.read_parquet(export_dir / "cell_boundaries.parquet")
if "segger_cell_id" in bd.columns:
    bd = bd.set_index("segger_cell_id")
bd.index = bd.index.astype(str).rename("cell_id")

adata = ad.read_h5ad(export_dir / "adata.h5ad")
adata.uns.pop("spatialdata_attrs", None)
adata.obs_names = adata.obs_names.astype(str)
adata.obs["region"] = pd.Categorical(["cell_boundaries"] * adata.n_obs)
adata.obs["segger_cell_id"] = adata.obs_names
bd = bd.loc[bd["n_transcripts"] >= snakemake.params.min_counts].copy()

transcripts = read_transcripts(
    export_dir / "transcripts.parquet", x="x", y="y", z="z",
    feature="feature_name", instance="segger_cell_id",
)

sdata = sd.SpatialData(
    images={"morphology_focus": xenium.images["morphology_focus"]},
    points={"transcripts": transcripts},
    shapes={
        "cell_boundaries": ShapesModel.parse(bd, transformations=transformations),
        "nucleus_boundaries": xenium.shapes["nucleus_boundaries"],
    },
    tables={"table": TableModel.parse(
        adata, region="cell_boundaries", region_key="region", instance_key="segger_cell_id",
    )},
)

sdata.write(snakemake.output.zarr, overwrite=True)
print(sdata)
