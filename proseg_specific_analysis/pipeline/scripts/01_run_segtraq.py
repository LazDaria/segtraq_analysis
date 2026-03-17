import segtraq
import pandas as pd
import anndata as ad
import tifffile as tiff
import numpy as np
import geopandas as gpd
import spatialdata as sd
import gzip
import shapely
import json
import spatialdata_io
import scanpy as sc

from pathlib import Path
from scipy.sparse import csr_matrix
from spatialdata.transformations import (
    get_transformation,
    set_transformation,
)


def read_geojson_gz(path):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    return gpd.GeoDataFrame.from_features(data["features"])

xenium_path = Path(snakemake.input.xenium_path)
proseg_zarr = Path(snakemake.input.proseg_zarr)
proseg_polygon_path = Path(snakemake.input.proseg_polygon_path)
output_path = Path(snakemake.output.zarr_path)

sdata = sd.read_zarr(proseg_zarr)
sdata_xenium = spatialdata_io.xenium(
    xenium_path, cells_as_circles=False, cells_labels=False, nucleus_labels=False, morphology_mip=False
)

# renaming point columns
pts = sdata.points["transcripts"]
pts = pts.rename(
    columns={
        "x": "repositioned_x",
        "y": "repositioned_y",
        "z": "repositioned_z",
        "observed_x": "x",
        "observed_y": "y",
        "observed_z": "z",
    }
)
pts["gene"] = pts["gene"].astype("category")
sdata.points["transcripts"] = sd.models.PointsModel.parse(pts)

# getting the nucleus boundaries
polygons_layers_gz_path = proseg_polygon_path
shapes_dict = {}

polygons_layers_gdf = read_geojson_gz(polygons_layers_gz_path)
for z, gdf in polygons_layers_gdf.groupby("layer", sort=True):
    sdata.shapes[f"cell_boundaries_z{int(z)}"] = sd.models.ShapesModel.parse(
        gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    )
    sdata.shapes[f"cell_boundaries_z{int(z)}"].set_index(
        "cell", drop=True, inplace=True
    )  # make sure that index aligns with adata.obs[instance_key]

sdata.shapes["cell_boundaries"].set_index(
    "cell", drop=True, inplace=True
)  # make sure that index aligns with adata.obs[instance_key]

# also getting the morphology focus
sdata.images["morphology_focus"] = sdata_xenium.images["morphology_focus"]
nuc_boundaries = sdata_xenium.shapes["nucleus_boundaries"].reset_index()
nuc_boundaries.columns = ['cell_id', 'geometry']
sdata.shapes["nucleus_boundaries"] = nuc_boundaries

xenium_transformation = get_transformation(sdata_xenium.shapes["cell_boundaries"])
set_transformation(sdata.shapes["cell_boundaries"], xenium_transformation)

for k, shape_layer in sdata.shapes.items():
    if k.startswith("cell_boundaries_z"):
        set_transformation(shape_layer, xenium_transformation)

set_transformation(sdata.points["transcripts"], xenium_transformation)

# putting everything into a segtraq object
st = segtraq.SegTraQ(
    sdata,
    points_cell_id_key="assignment",
    points_background_id=None,
    points_gene_key="gene",
    tables_area_key=None,
    tables_cell_id_key="cell",
    shapes_cell_id_key="cell",
    tables_centroid_x_key="centroid_x",
    tables_centroid_y_key="centroid_y",
)

# running methods
# excluding methods where we need transferred labels

# excluding control transcripts
st.filter_control_and_low_quality_transcripts(min_qv=None)

# BL
st.run_baseline()

# CS
adata = st.sdata.tables['table']
sc.pp.neighbors(adata)
st.run_clustering_stability()

# VL
st.vl.similarity_top_bottom()

# RS
st.run_region_similarity()
    
# PS
st.ps.distance_to_centroid()
st.ps.distance_to_membrane()
st.ps.membrane_distance_skewness()

# write result to zarr
st.sdata.write(output_path)

