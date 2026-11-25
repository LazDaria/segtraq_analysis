# Multi-sample analysis

Code for the manuscript section *"SegTraQ enables the identification of
low-quality samples"*: Fig. 3 and Extended Data Figs. 8 and 9.

## Data

- **CosMx lung adenocarcinoma tissue microarray 1** (GSM9046088, series
  GSE299786; 1000-plex panel; 18 cores imaged as 36 fields of view, FOVs),
  from Lermi et al. ([Nat. Commun. 2025](https://www.nature.com/articles/s41467-025-63414-1)).
  The authors processed the data with the CosMx SMI pipeline (expression
  matrix, metadata, FOV positions, polygons and transcripts). These files are
  downloaded from GEO.
- **Reference:** the lung adenocarcinoma scRNA-seq dataset of Lee et al. from
  [CZ CELLxGENE Discover](https://cellxgene.cziscience.com/collections/0bebef1a-4607-4584-9070-dacf89a0d635),
  with cell types from `author_cell_type_level_1`.

## Layout

```text
03_multi_sample_analysis/
  pipeline/     Snakemake workflow: download, split into one SpatialData object per FOV, run SegTraQ
  notebooks/    one notebook per figure + multi_sample_utils.py
```

All outputs go to `../data/03_multi_sample_analysis/`. `../data` is a symlink to
`/g/huber/projects/SegTraQ`:

```text
data/03_multi_sample_analysis/
  data_from_geo/   unzipped GEO files
  rna_seq/         lung_adenocarcinoma_scrnaseq.h5ad
  fov_zarrs/       one SpatialData object per FOV
  fov_metadata/    fov_list.txt, fov_bounds.csv (FOV positions on the TMA)
  segtraq_zarrs/   one SegTraQ-annotated SpatialData object per FOV
  archives/        segtraq_multisample_cosmx_tma1.zip (all segtraq_zarrs + fov_bounds.csv + README.txt)
  figures/         fig3_*, ed_fig8_*, ed_fig9_* (.png, .svg)
```

## 1. Run the pipeline

This needs Snakemake 9 with `snakemake-executor-plugin-slurm`. Conda builds
the environments from `pipeline/envs/`. SegTraQ v0.0.8 is installed in
`env_2.yaml`.

```bash
cd pipeline
snakemake -n --profile profile   # dry run
snakemake --profile profile
```

`01_fov_splitting.py` reads the CosMx files and writes one SpatialData
object per FOV. It uses a version of the spatialdata-io CosMx reader adapted
to build polygons from the published polygon file. `02_run_segtraq.py` runs
all SegTraQ modules (`run_all`). It removes control probes but disables
transcript quality filtering. It computes no nucleus-based metrics, because
nucleus boundaries are not available. The SegTraQ reference is the
scRNA-seq dataset above. The script also computes a UMAP for visualization
(`obsm["X_umap"]`). In doing so it log-normalizes `.X` and keeps the raw counts
in `layers["raw"]`.

`03_package_segtraq_zarrs.py` zips all SegTraQ-annotated FOV objects,
`fov_bounds.csv` and a `README.txt` into `archives/` for publication. Entries
are stored uncompressed because zarr chunks are already compressed.

## 2. Make the figures

Use the notebook environment `segtraq_notebooks`, created from
`01_simulation_analysis/pipeline/envs/segtraq.yaml`; it runs the notebooks of all chapters. Create it
once (skip the first line if it already exists):

```bash
mamba env create -n segtraq_notebooks -f ../../01_simulation_analysis/pipeline/envs/segtraq.yaml   # once
conda activate segtraq_notebooks
cd ../notebooks
jupyter nbconvert --to notebook --execute --inplace fig3.ipynb ed_fig8_tma_baseline.ipynb ed_fig9_contamination_examples.ipynb
```

| Figure | Notebook | Output |
|---|---|---|
| Fig. 3 | `fig3.ipynb` | `fig3_{a,b,c,d,e,f}` and `fig3_d_no_baseline` |
| Ext. Data Fig. 8: baseline metrics across the TMA | `ed_fig8_tma_baseline.ipynb` | `ed_fig8_{a,b,c}` |
| Ext. Data Fig. 9: contamination in four FOVs | `ed_fig9_contamination_examples.ipynb` | `ed_fig9_contamination_examples` |

Fig. 3 and Extended Data Fig. 8 are saved as separate panels and arranged
outside the notebooks. `fig3_d_no_baseline` is panel d computed without the
five Baseline metrics, which are then excluded from both the isolation forest
and the heatmap. Setting the `SEGTRAQ_MULTISAMPLE_DATA` environment variable
points the notebooks at a different output directory.

## Notes

- **Number of low-depth FOVs: 9, not 7.** Nine FOVs have a median of fewer
  than 100 transcripts per cell: 15 and 17–24. Fig. 3b and Extended Data
  Fig. 8 show all nine. The manuscript text says "We found seven FOVs with a
  median transcript count below 100" and needs to be corrected.
