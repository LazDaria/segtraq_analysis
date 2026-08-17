# Proseg-specific analysis

The goal of this analysis is to quantify how different aspects of Proseg affect segmentation quality. For example, we want to show the difference between treating the data as 2D or 3D, and the impact of transcript repositioning.

## Data origin
All data referenced here was used in: https://www.nature.com/articles/s41588-025-02497-4

Downloaded Xenium pancreas data from: https://www.10xgenomics.com/datasets/ffpe-human-pancreas-with-xenium-multimodal-cell-segmentation-1-standard

scRNAseq reference:
https://figshare.com/articles/dataset/Pancreatic_cancer_histopathology_spatial_transcriptomics_data_from_Zhou_et_al_/28514015?utm_source=chatgpt.com&file=52697672

scRNAseq reference 2:
https://datasets.cellxgene.cziscience.com/30747cff-bc75-41f1-8d64-e6144075ff5a.h5ad

## Pipeline
In order to apply SegTraQ, we first needed to download the data. Unfortunately, downloading from datadryad using curl was impossible. We hence manually downloaded the data from https://datadryad.org/dataset/doi:10.5061/dryad.jm63xsjb2 and put them into a folder called `MERFISH`.


Have a look at the snakemake pipeline in the `pipeline`folder. We used `snakemake==7.32.4`. To run, simply activate your snakemake environment and run:
```
tmux  # activate a tmux session to keep running when logged out
snakemake --profile profile  # -n to do a dry-run
```

Proseg was run with version 3.1.1.
