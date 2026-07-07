import geopandas as gpd
import spatialdata as sd
import gzip
import json

from pathlib import Path
from spatialdata.transformations import (
    get_transformation,
    set_transformation,
)

def read_geojson_gz(path):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    return gpd.GeoDataFrame.from_features(data["features"])

xenium_sdata = Path(snakemake.input.xenium_sdata)
proseg_zarr = Path(snakemake.input.proseg_zarr)
proseg_polygon_path = Path(snakemake.input.proseg_polygon_path)
output_path = Path(snakemake.output.spatialdata)

# read xenium data
sdata = sd.read_zarr(proseg_zarr)
sdata_xenium = sd.read_zarr(xenium_sdata)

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

# getting the cell shape boundaries for each z-layer
polygons_layers_gz_path = proseg_polygon_path
shapes_dict = {}

polygons_layers_gdf = read_geojson_gz(polygons_layers_gz_path)
for z, gdf in polygons_layers_gdf.groupby("layer", sort=True):
    sdata.shapes[f"cell_boundaries_z{int(z)}"] = sd.models.ShapesModel.parse(
        gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    )
    sdata.shapes[f"cell_boundaries_z{int(z)}"].set_index(
        "cell", drop=True, inplace=True
    )  

sdata.shapes["cell_boundaries"].set_index(
    "cell", drop=True, inplace=True
) 

# get morphology focus
sdata.images["morphology_focus"] = sdata_xenium.images["morphology_focus"]
for z in range(12):
    sdata.images[f"dapi_z{z}"] = sdata_xenium.images[f"dapi_z{z}"]

# get nucleus boundaries from xenium data and set the transformation
nuc_boundaries = sdata_xenium.shapes["nucleus_boundaries"].reset_index()
nuc_boundaries.columns = ['cell_id', 'geometry']
sdata.shapes["nucleus_boundaries"] = nuc_boundaries

xenium_transformation = get_transformation(sdata_xenium.shapes["cell_boundaries"])
set_transformation(sdata.shapes["cell_boundaries"], xenium_transformation)

for k, shape_layer in sdata.shapes.items():
    if k.startswith("cell_boundaries_z"):
        set_transformation(shape_layer, xenium_transformation)

set_transformation(sdata.points["transcripts"], xenium_transformation)

sdata.write(output_path, overwrite=True)