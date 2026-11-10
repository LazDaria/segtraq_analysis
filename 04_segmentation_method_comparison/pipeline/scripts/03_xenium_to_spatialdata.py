"""Build a SpatialData store from a Xenium output folder without cells.zarr.zip.

Points and shapes are in microns with a micron->pixel Scale to "global";
images are in pixels with an Identity transform (same as spatialdata-io).
"""
import json
from pathlib import Path

import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scanpy as sc
from dask_image.imread import imread
from shapely import GeometryType, from_ragged_array
from spatialdata import SpatialData
from spatialdata.models import Image2DModel, PointsModel, ShapesModel, TableModel
from spatialdata.transformations import Identity, Scale

xenium_dir = Path(snakemake.input.transcripts).parent
out_zarr = snakemake.output.zarr

with open(xenium_dir / "experiment.xenium") as f:
    pixel_size = json.load(f)["pixel_size"]
to_pixels = Scale([1.0 / pixel_size, 1.0 / pixel_size], axes=("x", "y"))


def decode(values) -> np.ndarray:
    """Xenium parquet sometimes stores strings as bytes."""
    s = pd.Series(values)
    if len(s) and isinstance(s.iloc[0], bytes):
        s = s.str.decode("utf-8")
    return s.astype(str).to_numpy()


def read_boundaries(path: Path) -> gpd.GeoDataFrame:
    """Vertex table -> one polygon per contiguous id (label_id if present, else cell_id)."""
    cols = pq.read_schema(path).names
    key = "label_id" if "label_id" in cols else "cell_id"
    t = pd.read_parquet(path, columns=list({key, "cell_id", "vertex_x", "vertex_y"}))
    ids = t[key].to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], len(t)]
    coords = np.ascontiguousarray(t[["vertex_x", "vertex_y"]].to_numpy(dtype=np.float64))
    ring_offsets = np.ascontiguousarray(np.r_[0, ends], dtype=np.int64)
    geom_offsets = np.arange(len(starts) + 1, dtype=np.int64)
    geoms = from_ragged_array(GeometryType.POLYGON, coords, offsets=(ring_offsets, geom_offsets))
    gdf = gpd.GeoDataFrame(
        {"cell_id": decode(t["cell_id"].to_numpy()[starts])},
        geometry=geoms,
        index=decode(ids[starts]),
    )
    invalid = ~gdf.is_valid
    if invalid.any():
        gdf.loc[invalid, "geometry"] = gdf.loc[invalid].geometry.buffer(0)
    return gdf


def read_morphology(xdir: Path):
    focus = xdir / "morphology_focus" / "morphology_focus_0000.ome.tif"
    img = imread(focus if focus.exists() else xdir / "morphology_focus.ome.tif")
    if img.ndim == 2:
        img = img[None]
    return Image2DModel.parse(
        img,
        dims=("c", "y", "x"),
        transformations={"global": Identity()},
        scale_factors=[2, 2, 2, 2],
        c_coords=["DAPI"] + [f"stain_{i}" for i in range(1, img.shape[0])],
    )


def read_transcripts(path: Path):
    tx = dd.read_parquet(path)
    for col in ("feature_name", "cell_id"):
        if isinstance(tx[col].head(1).iloc[0], bytes):
            tx[col] = tx[col].map_partitions(lambda s: s.str.decode("utf-8"), meta=(col, str))
    tx["feature_name"] = tx["feature_name"].astype(
        pd.CategoricalDtype(tx["feature_name"].drop_duplicates().compute())
    )
    return PointsModel.parse(
        tx,
        coordinates={"x": "x_location", "y": "y_location", "z": "z_location"},
        feature_key="feature_name",
        instance_key="cell_id",
        transformations={"global": to_pixels},
        sort=True,
    )


cell_bd = read_boundaries(xenium_dir / "cell_boundaries.parquet")
nuc_bd = read_boundaries(xenium_dir / "nucleus_boundaries.parquet")

adata = sc.read_10x_h5(xenium_dir / "cell_feature_matrix.h5", gex_only=True)
meta = pd.read_parquet(xenium_dir / "cells.parquet")
meta["cell_id"] = decode(meta["cell_id"])
meta = meta.set_index("cell_id", drop=False).loc[adata.obs_names.astype(str)]
adata.obs = meta.reset_index(drop=True).set_index(adata.obs_names)
adata.obsm["spatial"] = adata.obs[["x_centroid", "y_centroid"]].to_numpy()
adata.obs["region"] = pd.Categorical(["cell_boundaries"] * adata.n_obs)

sdata = SpatialData(
    images={"morphology_focus": read_morphology(xenium_dir)},
    points={"transcripts": read_transcripts(xenium_dir / "transcripts.parquet")},
    shapes={
        "cell_boundaries": ShapesModel.parse(cell_bd, transformations={"global": to_pixels}),
        "nucleus_boundaries": ShapesModel.parse(nuc_bd, transformations={"global": to_pixels}),
    },
    tables={
        "table": TableModel.parse(
            adata, region="cell_boundaries", region_key="region", instance_key="cell_id"
        )
    },
)

Path(out_zarr).parent.mkdir(parents=True, exist_ok=True)
sdata.write(out_zarr)
print(sdata)