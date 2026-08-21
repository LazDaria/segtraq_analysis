import numpy as np
import tifffile

img = tifffile.imread(snakemake.input.morphology)
print("input morphology:", img.shape, img.dtype)

if img.ndim == 2:
    dapi_2d = img
elif img.ndim == 3:
    dapi_2d = img.max(axis=0)
else:
    raise ValueError(f"Expected a 2D or 3D morphology image, got shape {img.shape}")

pad_bottom = int(snakemake.params.pad_bottom)
if pad_bottom:
    dapi_2d = np.pad(dapi_2d, ((0, pad_bottom), (0, 0)))

print("output DAPI:", dapi_2d.shape, dapi_2d.dtype)
tifffile.imwrite(snakemake.output.dapi, dapi_2d)
