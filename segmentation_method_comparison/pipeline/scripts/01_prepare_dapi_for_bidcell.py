import tifffile as tiff
from pathlib import Path

xenium_dir = Path(snakemake.input.transcripts).parent

dapi = tiff.imread(
    xenium_dir / "morphology_focus/morphology_focus_0000.ome.tif",
    is_ome=False,
    level=0
)
tiff.imwrite(xenium_dir / "dapi_px.tif", dapi)