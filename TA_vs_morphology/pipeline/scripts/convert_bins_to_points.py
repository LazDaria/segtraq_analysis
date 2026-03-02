from pathlib import Path

import segtraq
import spatialdata_io


def _safe_delete(mapping, key: str):
    """Delete key from a SpatialData dict-like container if present."""
    if key in mapping:
        del mapping[key]

def crop(ws, bb_xmin, bb_ymin, bb_xmax, bb_ymax, cs):
    return ws.query.bounding_box(
        axes=["x", "y"],
        min_coordinate=[bb_xmin, bb_ymin],
        max_coordinate=[bb_xmax, bb_ymax],
        target_coordinate_system=cs,
    )


def main():
    sample_dir = Path(snakemake.params.sample_dir)  # noqa: F821
    output_zarr = Path(snakemake.output.zarr)       # noqa: F821

    tables_key = snakemake.params.tables_key        # noqa: F821
    bins_shapes_key = snakemake.params.bins_shapes_key  # noqa: F821
    coordinate_system = snakemake.params.coordinate_system  # noqa: F821
    cell_shapes_key = snakemake.params.cell_shapes_key      # noqa: F821

    if not sample_dir.exists():
        raise FileNotFoundError(
            f"Expected {sample_dir} to exist. "
            f"Check that .tar.gz was extracted into {sample_dir}."
        )

    # Load Visium HD
    sdata_visium = spatialdata_io.visium_hd(
        sample_dir,
        load_nucleus_segmentations=True,
        bin_size=2,
    )

    # Convert bins to points (molecules-like points)
    sdata_visium = segtraq.bins_to_molecules_points(
        sdata_visium,
        tables_key=tables_key,
        bins_shapes_key=bins_shapes_key,
        coordinate_system=coordinate_system,
        cell_shapes_key=cell_shapes_key,
        background_id="UNASSIGNED",
        chunk_bins=50_000,
    )

    _safe_delete(sdata_visium.points, f"{bins_shapes_key}_centroids")
    _safe_delete(sdata_visium.shapes, bins_shapes_key)
    _safe_delete(sdata_visium.tables, "nucleus_segmentations")
    _safe_delete(sdata_visium.tables, tables_key)
    
    # crop - delete later
    bb_xmin = 10000
    bb_ymin = 10000
    bb_w = 5000
    bb_h = 5000


    bb_xmax = bb_xmin + bb_w
    bb_ymax = bb_ymin + bb_h
    sdata_visium_crop = crop(sdata_visium, bb_xmin, bb_ymin, bb_xmax, bb_ymax, cs=coordinate_system)

    sdata_visium_crop.write(str(output_zarr), overwrite=True)

if __name__ == "__main__":
    main()