import spatialdata_io
import dask.array as da
import tifffile
from spatialdata.models import Image3DModel, Image2DModel
from spatialdata.transformations import get_transformation
from pathlib import Path

xenium_path = Path(snakemake.input.transcripts).parent
sdata_out = Path(snakemake.output.spatialdata)

sdata = spatialdata_io.xenium(
    xenium_path,
    cells_as_circles=False,
    cells_labels=False,
    nucleus_labels=False,
    morphology_mip=False,
)

store = tifffile.imread(xenium_path / "morphology.ome.tif", aszarr=True)
stack = da.from_zarr(store, component="0")

trafo = get_transformation(sdata.images["morphology_focus"], "global")

stack_c = stack[:, None, :, :]  # z, c, y, x

sdata.images["morphology_dapi_zstack"] = Image3DModel.parse(
    stack_c,
    dims=("z", "c", "y", "x"),
    c_coords=["DAPI"],
    transformations={"global": trafo},
)

img3d = sdata.images["morphology_dapi_zstack"]
arr = img3d["scale0"].image if hasattr(img3d, "keys") and "scale0" in img3d else img3d

for z in range(12):
    plane = arr.isel(z=z, c=[0])

    sdata.images[f"dapi_z{z}"] = Image2DModel.parse(
        plane,
        dims=("c", "y", "x"),
        c_coords=["DAPI"],
    )

del sdata.images["morphology_dapi_zstack"]

sdata.write(sdata_out, overwrite=True)