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

# THIS DOES NOT CONTAIN COUNTS, SO WE CANNOT USE IT
# reading the reference RNAseq dataset
#adata_ref = ad.read_h5ad(snakemake.input.reference_h5ad)
#print(adata_ref)
# setting the var names to the gene symbols
#adata_ref.var_names = adata_ref.var['features'].values

# running methods
st.run_baseline()

#shapes_key_list = ["cell_boundaries_z0", "cell_boundaries_z1", "cell_boundaries_z2", "cell_boundaries_z3"]
#st.run_volume(
#    adata_ref=adata_ref,
#    ref_cell_type="Cell_type",
#    heterotypic_overlap_kwargs={"shapes_key_list": shapes_key_list},
#)
st.vl.similarity_top_bottom()
st.vl.vertical_signal_integrity_per_cell()

st.run_clustering_stability()
st.run_region_similarity()
st.ps.distance_to_centroid()
st.ps.distance_to_membrane()
st.ps.membrane_distance_skewness()

# write result to zarr
st.sdata.write(output_path)

