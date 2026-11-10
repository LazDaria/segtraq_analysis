# Multi-Sample Analysis

## Data Origin
Original publication for TMA data: https://www.nature.com/articles/s41467-025-63414-1

CosMx data, downloaded from: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE299786

For now, we are only considering one TMA: GSM9046088, Lung_Adenocarcinoma_TMA1_CosMx

For the scRNAseq, I initially used this dataset: https://cellxgene.cziscience.com/collections/0bebef1a-4607-4584-9070-dacf89a0d635

## Data Processing
Processing already performed by the authors (see [here](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9046088)):
CosMx SMI pipeline was performed to generate expMat, metadata, FOV positions, polygon and tx files.

In order to apply SegTraQ, we first processed the data so that every FOV is a single spatialdata object. This is done with the snakemake pipeline in the `pipeline`folder. We used `snakemake==7.32.4`. To run, simply activate your snakemake environment and run:
```
tmux  # activate a tmux session to keep running when logged out
snakemake --profile profile  # -n to do a dry-run
```