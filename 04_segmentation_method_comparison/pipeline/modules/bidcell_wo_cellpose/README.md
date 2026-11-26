# BIDCell segmentation without Cellpose

This Snakemake workflow runs BIDCell with nuclear seeds taken from the Xenium
nucleus segmentation rather than from Cellpose. It rasterizes the Xenium
nucleus polygons, runs BIDCell, builds the cell-gene matrix and computes
centroids.

The comparison pipeline (`04_segmentation_method_comparison/pipeline`)
imports it as a Snakemake module, and its rules run with a `bidcell_` prefix
in the same DAG. That pipeline handles downloads, reference preparation,
SpatialData conversion and SegTraQ. This workflow only consumes prepared
inputs.

## Layout

The folder mirrors the comparison pipeline:

```text
bidcell_wo_cellpose/
  Snakefile
  config.yaml          paths, inputs and BIDCell training settings
  xenium_breast.yaml   BIDCell model template (pixel sizes, patch size, elongated cell types, loss weights)
  profile/             SLURM profile for running this workflow on its own
  envs/                conda environments: nuclei, preprocessing, bidcell
  scripts/             01-prepare_xenium_nuclei.py ... 04-get_centroids.py
```

## Inputs

`inputs` in `config.yaml` lists six files. The comparison pipeline
overrides them when importing this workflow:

- compressed transcript CSV with Xenium coordinates and gene names
- Xenium `nucleus_boundaries.parquet`
- Xenium `morphology.ome.tif`
- BIDCell reference CSV, and positive and negative marker CSVs

## Processing

1. `01-prepare_xenium_nuclei.py`:
   - Rasterizes the Xenium nucleus polygons into `nuclei_xenium.tif` on
     BIDCell's 1 µm grid (`xenium_breast.yaml`: `target_pix_um: 1.0`,
     native Xenium pixels of 0.2125 µm). It uses pixel centres and
     `all_touched=False`, and repairs invalid polygons with `buffer(0)`, as
     the Xenium SpatialData reader does.
   - Writes the mapping from BIDCell nucleus IDs to Xenium cell IDs to
     `nuclei_xenium_id_map.csv`.
   - Writes a maximum projection of the DAPI stack to `dapi_resized.tif`.
2. `02-run_bidcell.py` generates expression maps and patches, annotates
   nuclei, trains, predicts and postprocesses. It does not run Cellpose.
3. `03-make_cell_gene_matrix.py` builds the cell-gene matrix of the selected
   run.
4. `04-get_centroids.py` writes cell centroids in mask pixels.

Settings used in the manuscript (in `config.yaml` and
`xenium_breast.yaml`):
- 2 epochs of 4,000 steps, with prediction at epoch 2, step 4,000
- patch size 48 and all loss weights 1
- elongated cell types: perivascular, stromal, endothelial, myoepithelial

## Outputs

```text
<work_root>/
  nuclei_xenium.tif, nuclei_xenium_id_map.csv, dapi_resized.tif
  model_outputs/<timestamp>/        BIDCell training and prediction outputs
  .bidcell_timestamp                timestamp of the selected run
  .segmentation_complete
  results/
    segmentation.tif                symlink to the selected run's labels
    transcripts.csv                 symlink to the processed transcripts
    cell_gene_matrix.csv            copy of the selected run's matrix
    centroids.csv                   cell_id, x, y in mask pixels
```

The BIDCell working directory, including expression maps, takes about 50 GB.
The comparison pipeline's SpatialData adapter converts mask coordinates to
microns with the pixel sizes above. It joins the centroids by cell ID and
uses the original Xenium nucleus polygons, not the rasterized seeds.

## Reusing a completed run

Set `bidcell.existing_timestamp` to the directory name of a completed run
under `model_outputs/`, e.g. `2026_11_02_22_19_14`. The `reuse_bidcell` rule
then publishes that run's labels and transcripts without GPU training. That
run must have used the current nuclear masks, transcripts and model
settings. Leave the value `null` to train.

## Running on its own

From this folder, with Snakemake 9 and `snakemake-executor-plugin-slurm`:

```bash
snakemake -n --profile profile
snakemake --profile profile
```

All six inputs must already exist, because this workflow does not download
anything. Default paths point to the repository-level
`data/04_segmentation_method_comparison/`. `run_bidcell` requests one GPU
on `gpu-training` (`profile/config.yaml`). When the comparison pipeline
imports this workflow, its own profile sets the resources for the prefixed
rule names (e.g. `bidcell_run_bidcell`).

## Validation

On the breast B2 dataset, rasterization kept all 148,150 Xenium nuclei. The
median area ratio of rasterized to original polygons was 0.991.
