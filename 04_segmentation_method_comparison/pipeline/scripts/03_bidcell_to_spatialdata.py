"""Combine explicit BIDCell results with the prepared Xenium SpatialData store."""
from pathlib import Path

import anndata as ad
import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import spatialdata as sd
import tifffile
from rasterio.features import shapes
from scipy.sparse import csr_matrix
from shapely.geometry import shape
from spatialdata.transformations import get_transformation
import yaml
from shapely.affinity import scale


def labels_to_shapes(labels, pixel_size):
    if labels.ndim != 2:
        raise ValueError("BIDCell labels must be a 2-D image")
    if labels.max() > np.iinfo(np.int32).max:
        raise ValueError("Cell IDs exceed the signed int32 range")
    ids, geometries = [], []
    for mapping, value in shapes(labels.astype(np.int32), mask=labels != 0, connectivity=4):
        ids.append(int(value))
        # Geometry coordinates, like transcript coordinates, are in microns.
        geometries.append(scale(
            shape(mapping), xfact=pixel_size, yfact=pixel_size, origin=(0, 0),
        ))
    result = gpd.GeoDataFrame({"cell_id": ids}, geometry=geometries).set_index("cell_id")
    result = result.dissolve(by="cell_id")

    # simplified creates overlapping polygons
    #result["geometry"] = shapely.simplify(result.geometry.values, 0.5 * pixel_size,
    #                                       preserve_topology=True)
    return result


with open(snakemake.input.template) as handle:
    config = yaml.safe_load(handle)
affine = config["affine"]
target_um = float(affine["target_pix_um"])
scale_x = float(affine["base_pix_x"]) / target_um
scale_y = float(affine["base_pix_y"]) / target_um
if config["transcripts"].get("shift_to_origin", False) or any(
    affine.get(key, 0) for key in ("global_shift_x", "global_shift_y")
):
    raise ValueError("SpatialData export requires the unshifted Xenium origin")

# This is the common Xenium store built without spatialdata_io.xenium().
xenium = sd.read_zarr(snakemake.input.xenium_zarr)
transformations = get_transformation(xenium.shapes["cell_boundaries"], get_all=True)

matrix = pd.read_csv(snakemake.input.matrix, index_col=0)
# Older runs added centroid columns to this CSV; recompute the join explicitly.
matrix = matrix.drop(columns=["x", "y"], errors="ignore")
centroids = pd.read_csv(snakemake.input.centroids)
if matrix["cell_id"].duplicated().any() or centroids["cell_id"].duplicated().any():
    raise ValueError("Cell matrix and centroids must have unique cell IDs")
merged = matrix.merge(centroids, on="cell_id", how="left", validate="one_to_one")
if merged[["x", "y"]].isna().any().any():
    raise ValueError("Missing centroids for one or more matrix cell IDs")
genes = [column for column in matrix.columns if column != "cell_id"]
obs = merged[["cell_id", "x", "y"]].copy()
obs["cell_id"] = obs["cell_id"].astype(np.int64)
obs.index = pd.Index(obs["cell_id"].astype(str), name="cell")
obs[["x", "y"]] *= target_um
obs["region"] = pd.Categorical(["cell_boundaries"] * len(obs))
adata = ad.AnnData(
    X=csr_matrix(merged[genes].to_numpy(dtype=np.int32)), obs=obs,
    var=pd.DataFrame(index=pd.Index(genes)),
)
adata.obsm["spatial"] = obs[["x", "y"]].to_numpy()

cell_labels = tifffile.imread(snakemake.input.segmentation)
cell_shapes = labels_to_shapes(cell_labels, target_um)

if set(cell_shapes.index) != set(obs["cell_id"]):
    raise ValueError("Segmentation label IDs do not match the cell-gene matrix")

# Nuclear prior exactly as given to BIDCell, vectorised with the same call as the cell labels,
# so nuclei and cells keep the pixel relationship BIDCell trained on.
nucleus_labels = tifffile.imread(snakemake.input.nuclei)
if nucleus_labels.shape != cell_labels.shape:
    raise ValueError("Nucleus and cell label images must have the same shape")
nucleus_shapes = labels_to_shapes(nucleus_labels, target_um)

# Preserve the exact OpenCV nearest-neighbour assignment used by BIDCell's
# make_cell_gene_mat, including its rounding at the original image resolution.
transcripts = pd.read_csv(snakemake.input.transcripts, index_col=0)
columns = config["transcripts"]
transcripts = transcripts.rename(columns={
    "cell_id": "original_cell_id",
    columns["x_col"]: "x", columns["y_col"]: "y",
    columns["gene_col"]: "feature_name", "z_location": "z",
})
height, width = cell_labels.shape
width_px = round(width / scale_x)
height_px = round(height / scale_y)
rescaled = cv2.resize(cell_labels.astype(np.int32), (width_px, height_px),
                      interpolation=cv2.INTER_NEAREST)
x = transcripts["x"].div(scale_x).round().to_numpy(dtype=np.int64)
y = transcripts["y"].div(scale_y).round().to_numpy(dtype=np.int64)
valid = (x >= 0) & (y >= 0) & (x < width_px) & (y < height_px)
assignments = np.zeros(len(transcripts), dtype=np.int64)
assignments[valid] = rescaled[y[valid], x[valid]]
del rescaled
transcripts["cell_id"] = assignments
transcripts[["x", "y"]] *= target_um
transcripts["feature_name"] = transcripts["feature_name"].astype("category")

counts = (
    transcripts.loc[transcripts["cell_id"] != 0]
    .groupby(["cell_id", "feature_name"], observed=True).size()
    .unstack(fill_value=0)
    .reindex(index=obs["cell_id"], columns=genes, fill_value=0)
)
if not np.array_equal(counts.to_numpy(), merged[genes].to_numpy()):
    raise ValueError("Transcript assignments disagree with the BIDCell cell-gene matrix")

sdata = sd.SpatialData(
    images={"morphology_focus": xenium.images["morphology_focus"]},
    points={"transcripts": sd.models.PointsModel.parse(
        transcripts, feature_key="feature_name", instance_key="cell_id",
        transformations=transformations,
    )},
    shapes={
        "cell_boundaries": sd.models.ShapesModel.parse(cell_shapes, transformations=transformations),
        "nucleus_boundaries": sd.models.ShapesModel.parse(nucleus_shapes, transformations=transformations),
    },
    tables={"table": sd.models.TableModel.parse(
        adata, region_key="region", region="cell_boundaries", instance_key="cell_id",
    )},
)
Path(snakemake.output.zarr).parent.mkdir(parents=True, exist_ok=True)
sdata.write(snakemake.output.zarr)
