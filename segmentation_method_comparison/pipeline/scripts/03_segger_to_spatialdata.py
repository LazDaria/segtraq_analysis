"""Build a SpatialData store from a Xenium output folder and add segger's results.

The GEO deposit lacks cells.zarr.zip, which current spatialdata-io requires, so the
Xenium elements are read directly from the parquet / h5 / OME-TIFF files here.
Works with the newest spatialdata.

Coordinate convention (same as spatialdata-io): points and shapes are stored in
microns with a micron->pixel Scale to the "global" coordinate system; images are in
pixels with an Identity transform.

Usage:
    python segger_to_spatialdata.py <xenium_dir> <segger_export_dir> <out.zarr>
"""
import json
import sys
from pathlib import Path

import anndata as ad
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

xenium_dir, export_dir, out_zarr = (Path(p) for p in sys.argv[1:4])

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
    # shapely needs C-contiguous float64 coords and int64 offsets; a pandas column
    # selection gives a Fortran-ordered array, hence the explicit copies
    coords = np.ascontiguousarray(t[["vertex_x", "vertex_y"]].to_numpy(dtype=np.float64))
    ring_offsets = np.ascontiguousarray(np.r_[0, ends], dtype=np.int64)
    geom_offsets = np.arange(len(starts) + 1, dtype=np.int64)
    geoms = from_ragged_array(GeometryType.POLYGON, coords, offsets=(ring_offsets, geom_offsets))
    gdf = gpd.GeoDataFrame(
        {"cell_id": decode(t["cell_id"].to_numpy()[starts])},
        geometry=geoms,
        index=decode(ids[starts]),
    )
    # repair the occasional self-intersecting outline (buffer(0) keeps Polygon/MultiPolygon)
    invalid = ~gdf.is_valid
    if invalid.any():
        gdf.loc[invalid, "geometry"] = gdf.loc[invalid].geometry.buffer(0)
    return gdf


def read_morphology(xdir: Path):
    focus_dir = xdir / "morphology_focus"
    if (focus_dir / "morphology_focus_0000.ome.tif").exists():  # XOA >= 2.0
        img = imread(focus_dir / "morphology_focus_0000.ome.tif")
    else:  # XOA 1.x
        img = imread(xdir / "morphology_focus.ome.tif")
    if img.ndim == 2:
        img = img[None]
    return Image2DModel.parse(
        img,
        dims=("c", "y", "x"),
        transformations={"global": Identity()},
        scale_factors=[2, 2, 2, 2],
        c_coords=["DAPI"] + [f"stain_{i}" for i in range(1, img.shape[0])],
    )


def read_transcripts(path: Path, x="x_location", y="y_location", z="z_location",
                     feature="feature_name", instance="cell_id"):
    tx = dd.read_parquet(path)
    sample = tx[feature].head(1).iloc[0]
    if isinstance(sample, bytes):
        tx[feature] = tx[feature].map_partitions(lambda s: s.str.decode("utf-8"), meta=(feature, str))
    if instance in tx.columns and isinstance(tx[instance].head(1).iloc[0], bytes):
        tx[instance] = tx[instance].map_partitions(lambda s: s.str.decode("utf-8"), meta=(instance, str))
    cats = pd.CategoricalDtype(tx[feature].drop_duplicates().compute())
    tx[feature] = tx[feature].astype(cats)
    coords = {"x": x, "y": y}
    if z and z in tx.columns:
        coords["z"] = z
    return PointsModel.parse(
        tx,
        coordinates=coords,
        feature_key=feature,
        instance_key=instance if instance in tx.columns else None,
        transformations={"global": to_pixels},
        sort=True,
    )


# ---------------- Xenium (10x default segmentation) ----------------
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

# ---------------- segger ----------------
bd = gpd.read_parquet(export_dir / "cell_boundaries.parquet")
if "segger_cell_id" in bd.columns:
    bd = bd.set_index("segger_cell_id")
bd.index = bd.index.astype(str)
sdata.shapes["cell_boundaries_segger"] = ShapesModel.parse(
    bd, transformations={"global": to_pixels}
)

sadata = ad.read_h5ad(export_dir / "adata.h5ad")
# segger already tags its AnnData with spatialdata metadata; drop it so we can link the
# table to the boundaries element defined here
sadata.uns.pop("spatialdata_attrs", None)
sadata.obs_names = sadata.obs_names.astype(str)
sadata.obs["region"] = pd.Categorical(["cell_boundaries_segger"] * sadata.n_obs)
sadata.obs["segger_cell_id"] = sadata.obs_names
sdata.tables["table_segger"] = TableModel.parse(
    sadata,
    region="cell_boundaries_segger",
    region_key="region",
    instance_key="segger_cell_id",
)

sdata.points["transcripts_segger"] = read_transcripts(
    export_dir / "transcripts.parquet", x="x", y="y", z=None,
    feature="feature_name", instance="segger_cell_id",
)

sdata.write(out_zarr, overwrite=True)
print(sdata)