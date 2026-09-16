import numpy as np
import spatialdata as sd

from spatialdata.models import PointsModel
from spatialdata.transformations import (
    Affine,
    get_transformation,
    set_transformation,
)


dataset = snakemake.wildcards.dataset
coordinate_system = dataset

image_key = f"{dataset}_lowres_image"
visium_cell_key = f"{dataset}_cell_segmentations"
visium_nucleus_key = f"{dataset}_nucleus_segmentations"

sdata = sd.read_zarr(snakemake.input.proseg)
visium = sd.read_zarr(snakemake.input.visium)


# Use observed transcript positions while retaining ProSeg's repositioned ones.
pts = sdata.points["transcripts"].rename(columns={
    "x": "repositioned_x",
    "y": "repositioned_y",
    "z": "repositioned_z",
    "observed_x": "x",
    "observed_y": "y",
    "observed_z": "z",
})

pts["gene"] = pts["gene"].astype("category")
sdata.points["transcripts"] = PointsModel.parse(pts)


# Convert ProSeg coordinates to the Visium coordinate system 
# (microns per pixel obtained from scalefactors_json.json)
# This is done so that nuclear boundaries from Visium are aligned with the cell boundaries 
# which is required for region similarity module

mpp = 0.2737973928159521

transform = Affine(
    np.array([
        [0,       1 / mpp, 0],
        [1 / mpp, 0,       0],
        [0,       0,       1],
    ]),
    input_axes=("x", "y"),
    output_axes=("x", "y"),
)

for element in [
    sdata.shapes["cell_boundaries"],
    sdata.points["transcripts"],
]:
    set_transformation(
        element,
        transform,
        to_coordinate_system="visium_native",
    )

for key in ["cell_boundaries", "transcripts"]:
    sdata[key] = sdata.transform_element_to_coordinate_system(
        key,
        target_coordinate_system="visium_native",
    )


# Add corresponding Visium image and nuclei for visualization and region similarity module
sdata.images["morphology_focus"] = visium.images[image_key]
sdata.shapes["nucleus_boundaries"] = visium.shapes[visium_nucleus_key]

transformations = get_transformation(
    visium.shapes[visium_cell_key],
    get_all=True,
)

for element in [
    sdata.shapes["cell_boundaries"],
    sdata.points["transcripts"],
]:
    set_transformation(element, transformations, set_all=True)


# Crop after coordinate alignment.
cfg = snakemake.config["crop"]

if cfg["enabled"]:
    sdata = sdata.query.bounding_box(
        axes=["x", "y"],
        min_coordinate=[cfg["xmin"], cfg["ymin"]],
        max_coordinate=[
            cfg["xmin"] + cfg["width"],
            cfg["ymin"] + cfg["height"],
        ],
        target_coordinate_system=coordinate_system,
    )

sdata.write(snakemake.output[0], overwrite=True)