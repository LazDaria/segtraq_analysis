"""Write label centroids in BIDCell mask pixels; leave the count matrix intact."""
from pathlib import Path

import pandas as pd
import tifffile
from skimage.measure import regionprops_table

labels = tifffile.imread(snakemake.input.segmentation)
props = regionprops_table(labels, properties=("label", "centroid"))
centroids = pd.DataFrame(props).rename(columns={
    "label": "cell_id", "centroid-0": "y", "centroid-1": "x",
})
output = Path(snakemake.output.centroids)
output.parent.mkdir(parents=True, exist_ok=True)
centroids.to_csv(output, index=False)
print(f"Wrote {len(centroids):,} centroids to {output}")
