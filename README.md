# SegTraQ analysis

Code to reproduce the analyses and figures of

> **SegTraQ: A toolbox to assess segmentation and transcript assignment quality in spatial transcriptomics data**<br>
> Daria Lazic\*, Matthias Meyer-Bender\*, Martin Emons, Jieran Sun, Wolfgang Huber<br>
> *https://doi.org/10.64898/2026.12.08.772380*<br>
> \* equal contribution

All analyses use [SegTraQ](https://github.com/LazDaria/SegTraQ) v0.0.9.

## Contents

One folder per Results section, each with a Snakemake pipeline (downloads the
public data and runs the analysis), the figure notebooks and a README.

| Folder | Results section | Data | Figures |
|---|---|---|---|
| [`01_simulation_analysis`](01_simulation_analysis) | SegTraQ metrics capture common sources of segmentation errors in a simulation study | simulated with [STPuppeteer](https://stpuppeteer.readthedocs.io) | Fig. 1, Ext. Data Figs. 1–6 |
| [`02_volume_analysis`](02_volume_analysis) | SegTraQ quantifies segmentation quality in tissues with vertical cell overlap | Xenium mouse brain (10x Genomics) | Fig. 2, Ext. Data Fig. 7 |
| [`03_multi_sample_analysis`](03_multi_sample_analysis) | SegTraQ enables the identification of low-quality samples | CosMx lung adenocarcinoma TMA (GEO GSM9046088) | Fig. 3, Ext. Data Figs. 8–9 |
| [`04_segmentation_method_comparison`](04_segmentation_method_comparison) | SegTraQ guides the choice of a segmentation method | Xenium human breast (GEO GSM9509160) | Fig. 4, Ext. Data Fig. 10 |
| [`05_sequencing_based`](05_sequencing_based) | SegTraQ extends to sequencing-based spatial transcriptomics | Visium HD human ovarian cancer (10x Genomics) | Fig. 5, Ext. Data Fig. 11 |
| [`06_runtime_benchmark`](06_runtime_benchmark) | runtime benchmark | | TODO |

## Requirements

- Linux with [conda](https://conda-forge.org/download/) or mamba
- [Snakemake](https://snakemake.readthedocs.io) 9; the pipelines create their own conda environments
- [Proseg](https://github.com/dcjones/proseg) v3.2.0 on the `PATH` as `proseg_v3` (chapters 2, 4, 5)
- an NVIDIA GPU for Segger (chapter 4)

The pipelines run on SLURM
([snakemake-executor-plugin-slurm](https://snakemake.github.io/snakemake-plugin-catalog/plugins/executor/slurm.html)).
Adapt partitions, account and resources in each `pipeline/profile/config.yaml`
to your cluster. The largest jobs need up to 1 TB of memory.

## Data folder

Pipelines and notebooks use `data/<chapter>/` at the repository root. The
pipelines download all inputs and create all subfolders. Outputs are large
(over 300 GB for chapter 2), so `data/` can be a symlink to other storage:

```bash
ln -s /path/to/large/storage data   # optional
```

## Usage

```bash
cd 05_sequencing_based/pipeline
snakemake -n --profile profile   # dry run
snakemake --profile profile

# notebooks: one environment for all chapters (create once)
mamba env create -n segtraq_notebooks -f ../../01_simulation_analysis/pipeline/envs/segtraq.yaml
conda activate segtraq_notebooks
cd ../notebooks
jupyter nbconvert --to notebook --execute --inplace fig5.ipynb
```

Figures are written to `data/<chapter>/figures/` (PNG and SVG), the data
behind the chapter 4 panels to `data/04_segmentation_method_comparison/source_data/`.

## SegTraQ-annotated data

The [SpatialData](https://spatialdata.scverse.org) objects with all SegTraQ
metrics are available from BioStudies under accession [S-BSST3610](https://doi.org/10.6019/S-BSST3610).
Download them to explore the metrics or to run the notebooks without running
the pipelines. Each archive contains a `README.txt`; the pipelines write the
same archives to `data/<chapter>/archives/`.

## Citation

If you use SegTraQ in your research, please cite our preprint.

```bibtex
@article{2026segtraq,
  title   = {{SegTraQ}: A toolbox to assess segmentation and transcript assignment quality in spatial transcriptomics data},
  author  = {Lazic, Daria and Meyer-Bender, Matthias Fabian and Emons, Martin and Sun, Jieran and Huber, Wolfgang},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.08.772380},
  url     = {https://doi.org/10.64898/2026.12.08.772380}
}
```

## License

[MIT](LICENSE)

## Contact

Please open an [issue](https://github.com/LazDaria/segtraq_analysis/issues).
