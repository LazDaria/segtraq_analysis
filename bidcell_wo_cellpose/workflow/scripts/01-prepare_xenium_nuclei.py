"""Prepare BIDCell's DAPI projection, nuclear label TIFF and Xenium ID mapping.

Rasterize floating-point nuclear contours on BIDCell's pixel-centred grid.
The labels approximate Xenium's polygons; SpatialData keeps the original contours.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile
from rasterio.features import rasterize
from rasterio.transform import Affine
from ruamel.yaml import YAML
from shapely.geometry import Polygon

with Path(snakemake.input.template).open() as handle:
    cfg = YAML(typ="safe").load(handle)
affine = cfg["affine"]
pixel_size = float(affine["target_pix_um"])
scale_x = float(affine["base_pix_x"]) / pixel_size
scale_y = float(affine["base_pix_y"]) / pixel_size
pad_bottom = int(snakemake.params.pad_bottom)
if cfg["transcripts"].get("shift_to_origin", False) or any(
    affine.get(key, 0) for key in ("global_shift_x", "global_shift_y")
):
    raise ValueError("Xenium boundaries require an unshifted coordinate origin.")

for output in snakemake.output:
    Path(output).parent.mkdir(parents=True, exist_ok=True)

# Read one Z plane at a time instead of loading the entire morphology stack.
with tifffile.TiffFile(snakemake.input.morphology) as tif:
    series = tif.series[0]
    native_height, native_width = series.shape[-2:]
    projection = series.pages[0].asarray(maxworkers=4)
    for page in series.pages[1:]:
        np.maximum(projection, page.asarray(maxworkers=4), out=projection)

height = round((native_height + pad_bottom) * scale_y)
width = round(native_width * scale_x)
image_height = height - round(pad_bottom * scale_y)
dapi = np.zeros((height, width), dtype=projection.dtype)
dapi[:image_height] = cv2.resize(projection, (width, image_height), interpolation=cv2.INTER_AREA)
tifffile.imwrite(snakemake.output.dapi, dapi, bigtiff=True)
del projection, dapi

# Keep source order so compact BIDCell IDs match the existing ID mapping.
boundaries = pd.read_parquet(snakemake.input.boundaries)
has_label_id = "label_id" in boundaries and boundaries["label_id"].notna().all()
keys = ["cell_id", "label_id"] if has_label_id else ["cell_id"]
labels = tifffile.memmap(
    snakemake.output.nuclei, shape=(height, width), dtype=np.uint32,
    photometric="minisblack", bigtiff=True,
)
labels[:] = 0
vertices = boundaries[["vertex_x", "vertex_y"]].to_numpy(dtype=np.float64)
source_cells = boundaries["cell_id"].to_numpy()
source_labels = boundaries["label_id"].to_numpy() if has_label_id else None
geometries, mapping = [], []
for label, indices in enumerate(boundaries.groupby(keys, sort=False).indices.values(), start=1):
    polygon = Polygon(vertices[indices])
    if not polygon.is_valid:
        polygon = polygon.buffer(0)  # Same repair as the Xenium SpatialData reader.
    geometries.append((polygon, label))
    first = indices[0]
    mapping.append((label, str(source_cells[first]),
                    str(source_labels[first]) if has_label_id else ""))

# Pixel (row, col) is centred at (col*p, row*p), as in BIDCell's transcript maps.
p = pixel_size
rasterize(
    geometries, out=labels, fill=0, all_touched=False,
    transform=Affine(p, 0, -p / 2, 0, p, -p / 2),
)
if np.count_nonzero(np.unique(labels)) != len(mapping):
    raise ValueError("Rasterization lost nuclear labels; inspect resolution and overlaps.")
labels.flush()
del labels
pd.DataFrame(mapping, columns=["bidcell_nucleus_id", "xenium_cell_id", "xenium_label_id"]).to_csv(
    snakemake.output.id_map, index=False,
)
print(f"Saved a {height} × {width} nuclear mask and {len(mapping):,} ID mappings.")
