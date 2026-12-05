# Segmentation method comparison

Code for the manuscript section *"SegTraQ guides the choice of a segmentation
method"*: Fig. 4 and Extended Data Fig. 10.

Four segmentations of the Xenium human breast sample B2 (GSM9509160, series
GSE311609; 280-gene panel; `breast_breast_B2_B2`) are compared. All use the
Xenium nucleus segmentation and the same transcripts.

| Method | Description |
|---|---|
| Xenium | default nucleus expansion, from the Xenium output |
| Proseg | v3.2.0, default parameters. Transcripts that Proseg drops (more than 60 µm from any initial centroid) are added back as unassigned. Cell polygons per z layer are kept for the heterotypic overlap fraction. |
| Segger | v0.3.1, default parameters. Transcripts not counted by Segger are set to unassigned, and cells with fewer than 10 transcripts are removed. |
| BIDCell | v1.0.3, seeded with the Xenium nuclei instead of Cellpose (`pipeline/modules/bidcell_wo_cellpose`) |

The reference is the scFFPE-seq dataset of Janesick et al. (GSM7782698),
with cell types from Zenodo record 10076046. SegTraQ v0.0.9 runs all modules
on each segmentation.

## Layout

```text
04_segmentation_method_comparison/
  pipeline/
    Snakefile, config.yaml, profile/, envs/, scripts/
    modules/bidcell_wo_cellpose/   BIDCell workflow, imported as a Snakemake module
    tools/segger/                  Segger installation (created by the pipeline, not tracked)
  notebooks/    one notebook per figure + seg_comparison_utils.py
```

All outputs go to `../data/04_segmentation_method_comparison/`, in the `data/` folder at the repository
root (see the [main README](../README.md#data-folder)):

```text
data/04_segmentation_method_comparison/
  data/                      downloads and prepared inputs: xenium/, reference/{raw,prepared}/, preprocessed/
  segmentation_results/
    xenium/ proseg/ segger/  method outputs, SpatialData (*.zarr) and SegTraQ objects (*_segtraq.zarr)
    bidcell/                 BIDCell working directory (model_outputs/, results/, ...) and SpatialData
  archives/                  segtraq_segmentation_comparison_breast_breast_B2_B2.zip
  figures/                   fig4_{a,a_legend,b,...,g}.{png,svg} (one file per panel), ed_fig10_unassigned_area.{png,svg}
  source_data/               data behind each panel: fig4_{a..g}.csv, ed_fig10_{a,b}.csv
```

## 1. Run the pipeline

This needs:
- Snakemake 9 with `snakemake-executor-plugin-slurm`
- the Proseg v3 binary on the `PATH` as `proseg_v3`
- a GPU node for Segger and BIDCell. `install_segger` installs Segger with
  Pixi (CUDA 12.1 environment) into `pipeline/tools/segger`.

Resources, including those of the imported BIDCell rules (prefix `bidcell_`),
are in `pipeline/profile/config.yaml`.

```bash
cd pipeline
snakemake -n --profile profile   # dry run
snakemake --profile profile
```

Steps:
1. Download the Xenium output and the reference (`00-*`). Build the annotated
   reference h5ad, the transcript CSV and BIDCell's reference and marker
   CSVs (`01-*`, `02-*`).
2. Segment with Proseg, Segger and BIDCell. The BIDCell rules come from the
   imported module.
3. Convert each method to SpatialData (`03_*`). Each object contains its own
   cell boundaries, transcripts and table, plus the Xenium DAPI image and
   nucleus boundaries. Coordinates are in microns, and transcript z is
   restored from the Xenium transcripts.
4. Run SegTraQ on each object (`04_run_segtraq_<method>.py`). Each script
   also computes a UMAP for visualization; in doing so it log-normalizes `.X`
   and keeps the raw counts in `layers["raw"]`.
5. `05_package_segtraq_zarrs.py` zips the four SegTraQ objects (about 8 GB)
   with a `README.txt` into `archives/` for publication.

Settings in `pipeline/config.yaml`:
- **`downloads.reuse_existing: true`:** complete existing downloads (all
  files present and non-empty) are reused without rerunning the download
  rules.
- **`bidcell.existing_timestamp`:** setting this to a completed BIDCell run
  (a directory name under `model_outputs/`) publishes that run without GPU
  training. `null` trains a new model. BIDCell model settings are in
  `pipeline/modules/bidcell_wo_cellpose/` (`config.yaml`, `xenium_breast.yaml`), and the `bidcell` section
  of this config overrides them.

## 2. Make the figures

Use the notebook environment `segtraq_notebooks`, created from
`01_simulation_analysis/pipeline/envs/segtraq.yaml`; it runs the notebooks of all chapters. Create it
once (skip the first line if it already exists):

```bash
mamba env create -n segtraq_notebooks -f ../../01_simulation_analysis/pipeline/envs/segtraq.yaml   # once
conda activate segtraq_notebooks
cd ../notebooks
jupyter nbconvert --to notebook --execute --inplace fig4.ipynb ed_fig10_unassigned_area.ipynb
```

| Figure | Notebook |
|---|---|
| Fig. 4 (one file per panel, a–g, plus the cell-type legend of a) | `fig4.ipynb` |
| Ext. Data Fig. 10: signal loss and cell size per cell type | `ed_fig10_unassigned_area.ipynb` |

The notebooks read the results location from `pipeline/config.yaml`. The
`SEGTRAQ_SEGCOMP_RESULTS` environment variable overrides it.

## Validation

The Segger converter restores transcript z by joining on (x, y, gene). On the
original export, this matched all 9,608,917 Segger transcripts one-to-one,
with no missing or ambiguous matches.
