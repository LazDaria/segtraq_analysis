# BIDCell segmentation without Cellpose

This reusable Snakemake workflow prepares nuclear labels from Xenium boundary
polygons, runs BIDCell, builds the cell-gene matrix and calculates centroids.
It consumes prepared inputs. Downloads, scRNA-seq preparation, SpatialData
conversion and SegTraQ evaluation belong to `../04_segmentation_method_comparison`.

## Inputs

Set `inputs` in `config/config.yaml` to existing files:

- Compressed transcript CSV with Xenium coordinates/gene names
- Xenium `nucleus_boundaries.parquet`
- Xenium `morphology.ome.tif`
- BIDCell reference CSV and positive/negative marker CSVs

The comparison pipeline supplies these paths automatically when importing
this workflow as a module. Standalone execution requires all six inputs to
exist; this workflow never downloads missing inputs.

## Processing and outputs

1. Rasterize Xenium nuclear polygons into `<work_root>/nuclei_xenium.tif`,
   retaining the source-cell mapping in `nuclei_xenium_id_map.csv`. Rasterio
   uses floating-point contours and pixel centres aligned to BIDCell's rounded
   transcript grid (`all_touched=False`); invalid contours receive the same
   `buffer(0)` repair as the Xenium SpatialData reader. Mask size comes from
   morphology metadata, the model template's pixel size and configured padding.
2. Produce the auxiliary `dapi_resized.tif` expected by the workflow. This is
   a maximum projection for 3-D morphology, read one plane at a time; nuclear
   labels come exclusively from Xenium boundary polygons.
3. Generate expression maps/patches, annotate nuclei, train, predict and
   postprocess BIDCell. Cellpose segmentation is never invoked.
4. Build the cell-gene matrix and write label centroids separately.

With `paths.work_root` as the base directory, the public outputs are:

```text
<work_root>/
  nuclei_xenium.tif
  nuclei_xenium_id_map.csv
  dapi_resized.tif
  .bidcell_timestamp
  .segmentation_complete
  results/
    segmentation.tif       # symlink to the selected timestamp's labels
    transcripts.csv        # symlink to processed transcripts
    cell_gene_matrix.csv   # copy of the selected timestamp's matrix
    centroids.csv          # cell_id, x, y in segmentation-mask pixels
```

The original count matrix is left intact. The published copy gets a fresh
modification time to prevent repeated Snakemake script-change triggers.
The comparison SpatialData adapter joins centroids and converts mask
coordinates to microns using the model template. It copies the original
Xenium nuclear polygons into SpatialData as the common nuclear reference;
the rasterized seed masks are used only by BIDCell.
`paths.work_root` is the BIDCell working directory itself, defaulting to
`/g/huber/projects/CODEX/segtraq/data/20261103_segmentation_method_comparison/segmentation_results/bidcell`.
Timestamped model outputs and expression maps are written directly beneath
this root. Configuration changes do not move existing files; place or link
older run contents at the configured paths before selecting an existing run.
Keep the work directory on storage appropriate for the existing multi-terabyte
BIDCell expression maps.

## Execution

Run from this directory, using Snakemake 9 and the prepared inputs:

```bash
snakemake -n --profile profiles/slurm
snakemake --profile profiles/slurm
```

Set `bidcell.existing_timestamp` to an exact completed no-Cellpose run to
publish its labels/transcripts without training. Leave it `null` for a new
run. After changing nuclear rasterization, use `null` in the configuration
of the workflow being run (including the comparison pipeline's override) and
regenerate preprocessing, training and prediction before evaluating the new
segmentation. An existing run must match the configured nuclear masks and inputs.
Nuclear preparation has its own `workflow/envs/nuclei.yaml`; changing these
dependencies does not invalidate the shared transcript/reference environment.
The reuse rule publishes symlinks and a timestamp through a shell command, so
older linked files do not repeatedly trigger a Python script modification check.
`config/xenium_breast.yaml` retains the original model settings, including
`affine.target_pix_um: 1.0` and native Xenium pixels of `0.2125` microns.

The combined comparison workflow imports the segmentation rules into a
single DAG; there is no nested Snakemake process or second scheduler.

## Validation

The Rasterio conversion was checked on the configured breast B2 dataset: all
148,150 mapped nuclei were retained, and the median raster/original-polygon
area ratio was 0.991. Input polygon geometries matched those read into the
Xenium SpatialData store, and source-ID mappings were unchanged. A separate
pixel-centre check verified the transform used for BIDCell's rounded grid.
The DAPI projection and resize code were unchanged by this rasterization update.
