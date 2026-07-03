# Proseg-specific analysis

The goal of this analysis is to compare different segmentation methods on the same sample. We use a Xenium breast cancer sample here. Regarding methods, we want to look at Proseg, Bidcell, Segger and Xenium.

## Data origin
All data referenced here was used in: 

## Pipeline
In order to apply SegTraQ, we first needed to download the data.

Have a look at the snakemake pipeline in the `pipeline`folder. We used `snakemake==7.32.4`. To run, simply activate your snakemake environment and run:
```
tmux  # activate a tmux session to keep running when logged out
snakemake --profile profile  # -n to do a dry-run
```

Proseg was run with version 3.1.1.
For bidcell, we used the references from https://github.com/SydneyBioX/BIDCell/tree/main/data/sc_references.