"""Convert Xenium nucleus-boundary polygons into BIDCell's 2-D label TIFF.

Input:  GEO's nucleus_boundaries.parquet (vertex_x/y are in micrometers)
        plus raw morphology.ome.tif metadata for image dimensions.
Output:  BIDCell nuclear labels (uint32, 0=background, 1...N=nuclei) and
         the source-cell-ID mapping, both in the BIDCell data directory.

Unlike the original Xenium masks/0 in cells.zarr.zip, these are *rasterizations
of simplified polygons*. This GEO series does not distribute cells.zarr.zip.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile
from ruamel.yaml import YAML


with Path(snakemake.input.template).open() as handle:
    cfg = YAML(typ="safe").load(handle)

um_per_pixel = float(cfg["affine"]["target_pix_um"])
base_x = float(cfg["affine"]["base_pix_x"])
base_y = float(cfg["affine"]["base_pix_y"])

if bool(cfg.get("transcripts", {}).get("shift_to_origin", False)):
    raise ValueError(
        "This workflow expects shift_to_origin=false so nuclear labels and "
        "transcript coordinates use the same Xenium image origin."
    )
if int(cfg["affine"].get("global_shift_x", 0)) or int(cfg["affine"].get("global_shift_y", 0)):
    raise ValueError(
        "This workflow expects global_shift_x/y=0. Apply the same shift "
        "to the polygons before enabling shifted transcript coordinates."
    )

# This matches the original maximum_projection implementation: a 2-D
# input kept its YX shape, and a 3-D (Z,Y,X) input was projected along Z.
# Reading the shape from metadata avoids loading the huge TIFF into RAM.
with tifffile.TiffFile(snakemake.input.morphology) as tif:
    shape = tif.series[0].shape
if len(shape) not in (2, 3):
    raise ValueError(
        f"Expected 2-D (Y,X) or 3-D (Z,Y,X) Xenium morphology, got {shape}"
    )
native_height, native_width = map(int, shape[-2:])

height = round(
    (native_height + int(snakemake.params.pad_bottom))
    * base_y / um_per_pixel
)
width = round(native_width * base_x / um_per_pixel)
print(f"Morphology image shape: {shape}, padded nuclear mask shape: {(height, width)}")


# Generate DAPI maximum-intensity projection and resize to BIDCell resolution
out_dapi = Path(snakemake.output.dapi)
out_dapi.parent.mkdir(parents=True, exist_ok=True)

print(f"Generating resized DAPI: {out_dapi}")

# Read morphology image and project along Z
with tifffile.TiffFile(snakemake.input.morphology) as tif:
    image = tif.series[0].asarray()

mip = image.max(axis=0) if image.ndim == 3 else image
del image

# Resize to BIDCell resolution
resized = cv2.resize(
    mip,
    (width, height - round(snakemake.params.pad_bottom * base_y / um_per_pixel)),
    interpolation=cv2.INTER_AREA,
)
del mip

# Pad to match the nuclear masks
dapi = np.zeros((height, width), dtype=resized.dtype)
dapi[:resized.shape[0], :] = resized

tifffile.imwrite(out_dapi, dapi, bigtiff=True)

print(f"Saved resized DAPI: {out_dapi}")


print("Reading Xenium nucleus boundaries:", snakemake.input.boundaries)
df = pd.read_parquet(snakemake.input.boundaries)
required = {"cell_id", "vertex_x", "vertex_y"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in Xenium boundary Parquet: {sorted(missing)}")

# Starting with XOA 2.0, label_id may distinguish mask components.
# If absent, fall back to the Xenium cell ID. Preserve vertex order as stored
# in the Parquet (which is polygon contour order).
has_label_id = "label_id" in df.columns and df["label_id"].notna().all()
keys = ["cell_id", "label_id"] if has_label_id else ["cell_id"]
if df[list(required)].isna().any().any():
    raise ValueError("Nucleus boundaries contain missing IDs or vertex coordinates")

out_nuclei = Path(snakemake.output.nuclei)
out_map = Path(snakemake.output.id_map)
out_nuclei.parent.mkdir(parents=True, exist_ok=True)
out_map.parent.mkdir(parents=True, exist_ok=True)

# Write straight to a memory-mapped TIFF: a complete 0.2125 um/pixel image
# can occupy several GB, and numpy.zeros would require additional RAM.
print(f"Preparing label TIFF {width} x {height} pixels")
labels = tifffile.memmap(
    str(out_nuclei), shape=(height, width), dtype=np.uint32,
    photometric="minisblack", bigtiff=True,
)
labels[:] = 0

mapping = []
skipped = 0
out_of_bounds = 0

# Use ordered polygons and keep IDs compact: downstream BIDCell casts uint32
# TIFF labels to int32, so source mask IDs are not used directly.
for group_key, group in df.groupby(keys, sort=False):
    source_cell = group["cell_id"].iloc[0]
    source_label = group["label_id"].iloc[0] if has_label_id else ""
    coords = np.rint(
        group[["vertex_x", "vertex_y"]].to_numpy(dtype=np.float64)
        / um_per_pixel
    ).astype(np.int32)

    if len(coords) < 3:
        skipped += 1
        continue

    # Groups are usually a single closed polygon. Handle multiple polygons
    # in one group by cutting at each repeated first vertex (closed ring).
    rings = []
    start = 0
    for i in range(3, len(coords)):
        if np.array_equal(coords[i], coords[start]):
            rings.append(coords[start : i + 1])
            start = i + 1
    if start < len(coords) and len(coords) - start >= 3:
        rings.append(coords[start:])
    if not rings:
        rings = [coords]

    label = len(mapping) + 1
    if label >= np.iinfo(np.int32).max:
        raise OverflowError("Too many nuclei to represent in BIDCell int32 labels")

    painted = False
    for ring in rings:
        if len(ring) < 3:
            continue
        x0 = max(0, int(ring[:, 0].min()))
        y0 = max(0, int(ring[:, 1].min()))
        x1 = min(width, int(ring[:, 0].max()) + 1)
        y1 = min(height, int(ring[:, 1].max()) + 1)
        if x0 >= x1 or y0 >= y1:
            out_of_bounds += 1
            continue

        # cv2.fillPoly wants a C-contiguous writable region. Copy only the
        # small nucleus bounding box rather than the entire TIFF image.
        patch = np.ascontiguousarray(labels[y0:y1, x0:x1], dtype=np.int32)
        local_ring = (ring - np.array([x0, y0], dtype=np.int32))
        cv2.fillPoly(patch, [local_ring], color=int(label))
        labels[y0:y1, x0:x1] = patch
        painted = True

    if painted:
        mapping.append((label, str(source_cell), str(source_label)))
    else:
        skipped += 1

labels.flush()
del labels

if not mapping:
    raise RuntimeError("No Xenium nuclei could be rasterized. Check coordinate scale/origin.")
if skipped > 0.02 * (len(mapping) + skipped):
    raise RuntimeError(
        f"Too many nuclear polygons outside the morphology dimensions or invalid: "
        f"{skipped} skipped of {len(mapping) + skipped}. Check alignment."
    )

pd.DataFrame(
    mapping,
    columns=["bidcell_nucleus_id", "xenium_cell_id", "xenium_label_id"],
).to_csv(out_map, index=False)

print(f"Wrote {len(mapping):,} nuclear labels to {out_nuclei}")
print(f"Skipped {skipped} invalid/outside groups; {out_of_bounds} rings outside the image")
print(f"Source ID mapping: {out_map}")
