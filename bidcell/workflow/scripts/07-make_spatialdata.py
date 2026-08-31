import glob
import os

import anndata as ad
import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import spatialdata as sd
import spatialdata_io
import tifffile as tiff

from rasterio.features import shapes
from scipy.sparse import csr_matrix
from shapely.geometry import shape
from spatialdata.transformations import get_transformation, set_transformation


def labels_to_shapes(
    label_img: np.ndarray,
    simplify_tolerance: float | None = 0.5,
) -> gpd.GeoDataFrame:

    if label_img.ndim != 2:
        raise ValueError("Input label_img must be 2D.")

    lab = np.asarray(label_img)
    lab = lab.astype(np.int32, copy=False)
    mask = lab != 0

    geoms = []
    ids = []

    for geom_mapping, value in shapes(
        lab,
        mask=mask,
        connectivity=8,
    ):
        ids.append(int(value))
        geoms.append(shape(geom_mapping))

    gdf = gpd.GeoDataFrame(
        {"cell_id": ids, "geometry": geoms}
    ).set_index("cell_id")

    gdf = gdf.dissolve(
        by="cell_id",
        as_index=True,
    )

    if simplify_tolerance and simplify_tolerance > 0 and not gdf.empty:
        gdf["geometry"] = shapely.simplify(
            gdf.geometry.values,
            simplify_tolerance,
            preserve_topology=True,
        )

    return gdf


# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------

directory = str(snakemake.params.data_dir)
xenium_dir = str(snakemake.params.xenium_dir)

pattern = "cell_gene_matrices/2*/expr_mat.csv"
fps_expr_mat = glob.glob(f"{directory}/{pattern}")

if len(fps_expr_mat) != 1:
    raise RuntimeError(
        f"Expected exactly one expr_mat.csv, found {len(fps_expr_mat)}"
    )

fp_expr_mat = fps_expr_mat[0]

date = os.path.basename(
    os.path.dirname(fp_expr_mat)
)

base_dir = f"{directory}/model_outputs/{date}/test_output"

fps_cell_labels = glob.glob(
    base_dir + "/**/*_connected.tif",
    recursive=True,
)

if len(fps_cell_labels) != 1:
    raise RuntimeError(
        f"Expected exactly one connected TIFF, found {len(fps_cell_labels)}"
    )

fp_cell_labels = fps_cell_labels[0]

fp_nucleus_labels = os.path.join(
    directory,
    "nuclei.tif",
)

fp_transcripts = os.path.join(
    directory,
    "transcripts_processed.csv",
)


# ------------------------------------------------------------------
# Read expression matrix
# ------------------------------------------------------------------

merged_df = pd.read_csv(
    fp_expr_mat,
    index_col=0,
)

meta_cols = ["cell_id", "x", "y"]
expr_cols = [
    c for c in merged_df.columns
    if c not in meta_cols
]

obs = merged_df[meta_cols].copy()

obs["cell_id"] = obs["cell_id"].astype(np.int32)
obs["region"] = "cell_boundaries"
obs["region"] = obs["region"].astype("category")

X = csr_matrix(
    merged_df[expr_cols].to_numpy(dtype=np.int32)
)

var = pd.DataFrame(
    index=pd.Index(expr_cols)
)

adata = ad.AnnData(
    X=X,
    obs=obs,
    var=var,
)


# ------------------------------------------------------------------
# Read BIDCell segmentation
# ------------------------------------------------------------------

cell_labels = tiff.imread(
    fp_cell_labels
)

nucleus_labels = tiff.imread(
    fp_nucleus_labels
)

cell_shapes_gdf = labels_to_shapes(
    cell_labels,
    simplify_tolerance=0.5,
)

nucleus_shapes_gdf = labels_to_shapes(
    nucleus_labels,
    simplify_tolerance=0.5,
)


# ------------------------------------------------------------------
# Read transcripts and assign BIDCell cell IDs
# ------------------------------------------------------------------

transcripts_df = pd.read_csv(
    fp_transcripts,
    index_col=0,
)

transcripts_df.rename(
    columns={
        "cell_id": "original_cell_id",
        "x_location": "x",
        "y_location": "y",
        "z_location": "z",
    },
    inplace=True,
)

scale_pix_x = 0.2125
scale_pix_y = 0.2125

height, width = cell_labels.shape

height_pix = np.round(
    height / scale_pix_y
).astype(int)

width_pix = np.round(
    width / scale_pix_x
).astype(int)

cell_labels_rescaled = cv2.resize(
    cell_labels.astype(np.int32),
    (width_pix, height_pix),
    interpolation=cv2.INTER_NEAREST,
)

x = (
    transcripts_df["x"]
    .div(scale_pix_x)
    .round()
    .astype(int)
)

y = (
    transcripts_df["y"]
    .div(scale_pix_y)
    .round()
    .astype(int)
)

transcripts_df["cell_id"] = cell_labels_rescaled[
    y,
    x,
]

transcripts_df["feature_name"] = (
    transcripts_df["feature_name"]
    .astype("category")
)


# ------------------------------------------------------------------
# Check transcript-derived counts against expression matrix
# ------------------------------------------------------------------

point_counts = (
    transcripts_df.loc[
        transcripts_df["cell_id"] != 0
    ]
    .groupby(
        ["cell_id", "feature_name"],
        observed=True,
    )
    .size()
    .unstack(fill_value=0)
)

point_counts = point_counts.reindex(
    index=obs["cell_id"],
    columns=expr_cols,
    fill_value=0,
)

if not np.array_equal(
    point_counts.to_numpy(),
    merged_df[expr_cols].to_numpy(),
):
    raise ValueError(
        "Transcript assignments do not agree with the "
        "BIDCell cell-gene matrix."
    )

print(
    "Transcript assignments agree with the BIDCell cell-gene matrix."
)


# ------------------------------------------------------------------
# Build SpatialData
# ------------------------------------------------------------------

sdata_bidcell = sd.SpatialData(
    points={
        "transcripts": sd.models.PointsModel.parse(
            transcripts_df
        )
    },
    shapes={
        "cell_boundaries": sd.models.ShapesModel.parse(
            cell_shapes_gdf
        ),
        "nucleus_boundaries": sd.models.ShapesModel.parse(
            nucleus_shapes_gdf
        ),
    },
    tables={
        "table": sd.models.TableModel.parse(
            adata,
            region_key="region",
            region="cell_boundaries",
            instance_key="cell_id",
        )
    },
)


# ------------------------------------------------------------------
# Add Xenium morphology image and transformations
# ------------------------------------------------------------------

sdata_xenium = spatialdata_io.xenium(
    xenium_dir,
    cells_as_circles=False,
    cells_labels=False,
    nucleus_labels=False,
    morphology_mip=False,
)

sdata_bidcell.images["morphology_focus"] = (
    sdata_xenium.images["morphology_focus"]
)

xenium_transformation = get_transformation(
    sdata_xenium.shapes["cell_boundaries"]
)

set_transformation(
    sdata_bidcell.shapes["cell_boundaries"],
    xenium_transformation,
)

set_transformation(
    sdata_bidcell.shapes["nucleus_boundaries"],
    xenium_transformation,
)

set_transformation(
    sdata_bidcell.points["transcripts"],
    xenium_transformation,
)

# transform centroids to be aligned with transcripts and shapes
sdata_bidcell.tables["table"].obs["x"] = sdata_bidcell.tables["table"].obs["x"]/0.2125
sdata_bidcell.tables["table"].obs["y"] = sdata_bidcell.tables["table"].obs["y"]/0.2125

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------

sdata_bidcell.write(
    snakemake.output.zarr
)