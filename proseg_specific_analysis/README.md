# Proseg-specific analysis

The goal of this analysis is to quantify how different aspects of Proseg affect segmentation quality. For example, we want to show the difference between treating the data as 2D or 3D, and the impact of transcript repositioning.

## Data origin
All data referenced here was used in: https://www.nature.com/articles/s41588-025-02497-4

Downloaded Xenium pancreas data from: https://www.10xgenomics.com/datasets/ffpe-human-pancreas-with-xenium-multimodal-cell-segmentation-1-standard


## Deprecated: mouse ileum (ambiguous starting segmentation)

We went ahead with the mouse ileum dataset.

MERFISH data origin: https://datadryad.org/dataset/doi:10.5061/dryad.jm63xsjb2

Sc-RNAseq data origin: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92332

## Pipeline
In order to apply SegTraQ, we first needed to download the data. Unfortunately, downloading from datadryad using curl was impossible. We hence manually downloaded the data from https://datadryad.org/dataset/doi:10.5061/dryad.jm63xsjb2 and put them into a folder called `MERFISH`.


Have a look at the snakemake pipeline in the `pipeline`folder. We used `snakemake==7.32.4`. To run, simply activate your snakemake environment and run:
```
tmux  # activate a tmux session to keep running when logged out
snakemake --profile profile  # -n to do a dry-run
```

Proseg was run with version 3.1.1.
