# BIDCell Xenium breast cancer Snakemake pipeline

Python-only Snakemake workflow based on the supplied BIDCell scripts. The two R
steps are removed: the scRNA-seq reference stays as AnnData/H5AD and
`02-build_reference.py` directly creates the three BIDCell CSV files using the
manual percentile marker strategy from the original R fallback.

## Pipeline

1. Download Xenium output bundle and extract `transcripts.parquet`,
   `morphology.ome.tif`, and `gene_panel.json`.
2. Download the Janesick Chromium raw matrix and annotation workbook.
3. Build `Janesick_breastCancer_Chromium.h5ad`.
4. Convert Xenium transcript Parquet to gzipped CSV.
5. Build BIDCell reference + positive/negative marker matrices in Python.
6. Maximum-project the Xenium morphology image and preserve the original 4-row padding.
7. Run BIDCell preprocessing, 2 x 4000-step training, and prediction.
8. Calculate centroids using the supplied centroid procedure.
9. Symlink the large scratch output as `results/bidcell_output`.

## Before running

Edit `config/config.yaml`:

- set `paths.work_root` to a filesystem with **at least ~3.5-4 TB free**;
- paste the direct **Xenium Output Bundle** download URL into
  `downloads.xenium_bundle_url`.

The target 10x dataset page is:
`https://www.10xgenomics.com/datasets/xenium-prime-ffpe-human-breast-cancer`

The direct 10x CDN link is deliberately not guessed because it is not exposed
as a stable URL in the public dataset page HTML.

## Dry run

```bash
snakemake -n --software-deployment-method conda
```

Older Snakemake versions can use:

```bash
snakemake -n --use-conda
```

## Run on Slurm

Use the Snakemake Slurm executor/profile installed for your HPC. The rules
already declare their CPU, memory, walltime, GPU and disk requirements. In
particular, `run_bidcell` requests 32 threads, 100 GB RAM, one GPU, 48 GB GPU
memory, and documents a 4 TB working-space requirement.

## Important implementation notes

- BIDCell is pinned to `bidcell==1.0.3` with Python 3.10.
- The BIDCell environment uses CUDA-enabled PyTorch (`pytorch-cuda=11.8`). If
  your HPC driver/module setup requires another CUDA build, change only
  `workflow/envs/bidcell.yaml`.
- The original BIDCell YAML is preserved as `config/xenium_breast.yaml`.
  `04-run_bidcell.py` writes a runtime copy with absolute Snakemake paths and
  the configured CPU/training values.
- BIDCell writes timestamped model directories. Snakemake therefore tracks a
  `.bidcell_complete` marker after successful prediction instead of pretending
  those dynamic paths are fixed outputs.
- The Python reference implementation uses the same seed (2023), but NumPy and
  R do not have identical `sample()` implementations, so the exact subset of
  cells can differ from the old R version when a cell type has >2000 cells.
