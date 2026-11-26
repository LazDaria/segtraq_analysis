# Simulation study

Code for the manuscript section *"SegTraQ metrics capture common sources of
segmentation errors in a simulation study"*: Figure 1 and Extended Data
Figures 1–6.

Simulated data are generated with
[STPuppeteer](https://stpuppeteer.readthedocs.io) and evaluated with
SegTraQ v0.0.8. There are three sweeps:

| Sweep | Script | Conditions |
|---|---|---|
| Morphology | `scripts/morphology_sweep.py` | baseline; 20/40/60/80% of cells removed, merged or split |
| Leakage | `scripts/leakage_sweep.py` | leakage probability of sender transcripts 0, 0.2, 0.4, 0.6 |
| Mixing | `scripts/mixing_sweep.py` | baseline; fraction of mixed cells 0, 0.1, 0.2, 0.3, 0.4 |

## Layout

```text
01_simulation_analysis/
  scripts/      one script per sweep: simulate, run SegTraQ, write .zarr
  pipeline/     Snakemake workflow running the three sweeps on SLURM
  notebooks/    one notebook per figure + plotting_utils.py
```

All outputs go to `../data/01_simulation_analysis/`, in the `data/` folder at the repository
root (see the [main README](../README.md#data-folder)):

```text
data/01_simulation_analysis/
  morphology/   baseline.zarr, <perturbation>_f<fraction>.zarr, manifest.csv
  leakage/      sdata_leakage_<p>.zarr, manifest.csv
  mixing/       baseline.zarr, mixing_<m>.zarr, manifest.csv
  archives/     segtraq_simulation_{morphology,leakage,mixing}.zip
  figures/      fig1.{png,svg}, ed_fig<n>_*.{png,svg}
```

## 1. Run the sweeps

This needs Snakemake 9 with `snakemake-executor-plugin-slurm`. Conda builds
the environment from `pipeline/envs/segtraq.yaml`. Each sweep runs as one
SLURM job (`htc-el8`, 32 CPUs, 16 GB, 1 h; see `pipeline/profile/config.yaml`).

```bash
cd pipeline
snakemake -n --profile profile   # dry run
snakemake --profile profile
```

After each sweep, `scripts/package_sweep.py` zips its SpatialData objects into
`archives/` for publication. Each archive also contains the sweep's
`manifest.csv` and a `README.txt` describing the conditions and SpatialData
elements. Entries are stored uncompressed because zarr chunks are already
compressed.

## 2. Make the figures

Use one environment, `segtraq_notebooks`, created from the same file. It also runs the notebooks of all other chapters. Create it once
(skip the first line if it already exists):

```bash
mamba env create -n segtraq_notebooks -f envs/segtraq.yaml   # once
conda activate segtraq_notebooks
cd ../notebooks
jupyter nbconvert --to notebook --execute --inplace *.ipynb
```

| Figure | Notebook | Data |
|---|---|---|
| Fig. 1b–e | `fig1.ipynb` | morphology, leakage |
| Ext. Data Fig. 1: morphological perturbations | `ed_fig1_morphology_experiments.ipynb` | morphology |
| Ext. Data Fig. 2: metrics across morphological perturbations | `ed_fig2_morphology_metrics.ipynb` | morphology |
| Ext. Data Fig. 3: leakage, spatial and cell-type effects | `ed_fig3_leakage_extended.ipynb` | leakage |
| Ext. Data Fig. 4: metrics across leakage | `ed_fig4_leakage_metrics.ipynb` | leakage |
| Ext. Data Fig. 5: metrics and UMAPs across mixing | `ed_fig5_mixing.ipynb` | mixing |
| Ext. Data Fig. 6: metric correlations | `ed_fig6_correlation_matrix.ipynb` | all three |

Fig. 1a is a schematic drawn outside the notebooks, and `fig1.ipynb` leaves
its space empty. Setting the `SEGTRAQ_SIM_DATA` environment variable points
the notebooks at a different output directory.

## Notes

- STPuppeteer is installed from a local clone at a pinned commit (see
  `pipeline/envs/segtraq.yaml`) until its repository is public.
- The thresholds in Fig. 1b,e are set manually at the top of `fig1.ipynb` and
  are for illustration only. Two-component Gaussian-mixture thresholds did not
  fit: the IoU distribution has one mode per cell type, and for marker balanced
  accuracy and nucleus-cell similarity one component collapses onto the peak
  at 1 or 0.
