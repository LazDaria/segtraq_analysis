import numpy as np
import spatialdata_io
import segtraq

from spatialdata.models import PointsModel


dataset = snakemake.wildcards.dataset
coordinate_system = dataset

cell_key = f"{dataset}_cell_segmentations"
nucleus_key = f"{dataset}_nucleus_segmentations"
bin_key = f"{dataset}_square_002um"


def crop(sdata):
    cfg = snakemake.params.crop

    if not cfg["enabled"]:
        return sdata

    return sdata.query.bounding_box(
        axes=["x", "y"],
        min_coordinate=[cfg["xmin"], cfg["ymin"]],
        max_coordinate=[
            cfg["xmin"] + cfg["width"],
            cfg["ymin"] + cfg["height"],
        ],
        target_coordinate_system=coordinate_system,
    )


sdata = spatialdata_io.visium_hd(
    snakemake.params.dataset_dir,
    load_nucleus_segmentations=True,
    filtered_counts_file=False, #read all transcripts including those off-tissue to match proseg
    bin_size=2,
)

sdata = crop(sdata)

sdata = segtraq.bins_to_transcripts(
    sdata,
    bins_tables_key="square_002um",
    cells_tables_key="cell_segmentations",
    bins_shapes_key=bin_key,
    coordinate_system=coordinate_system,
    cell_shapes_key=cell_key,
    background_id="UNASSIGNED",
    chunk_bins=50_000,
)

# Remove no-longer-needed 2 µm bin elements.
sdata.points.pop(f"{bin_key}_centroids", None)
sdata.shapes.pop(bin_key, None)
sdata.tables.pop("nucleus_segmentations", None)
sdata.tables.pop("square_002um", None)


sdata.write(snakemake.output[0], overwrite=True)