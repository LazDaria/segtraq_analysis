# SegTraQ on sequencing-based data

Code for the manuscript section *"SegTraQ extends to sequencing-based spatial
transcriptomics"*: Fig. 5 and Extended Data Fig. 11.

The Visium HD Human Ovarian Cancer (fresh frozen) section is used. It was
profiled with the Human Transcriptome Probe Set v2.1.0, processed with
Space Ranger v4.0.1 and analysed at 2 µm bin resolution. Two segmentations
are compared:

| Method | Description |
|---|---|
| Visium HD | default Space Ranger cell segmentation (expanded nuclei from the H&E image). `segtraq.bins_to_transcripts` turns each bin count into one transcript at the bin centroid and assigns it to the cell whose polygon contains that centroid. |
| Proseg | v3.2.0 in Visium HD mode on the binned outputs and the Space Ranger barcode mappings. Counts are assigned individually and kept at their observed bin centroid. |

The reference for the supervised metrics is the 17k Ovarian Cancer scFFPE
dataset. Three tumour subclusters are removed (MT-high Jun+/Fos+,
inflammatory, VEGFA+), tumour cells are merged with malignant cells lining
cysts, and tumour-associated fibroblasts are merged with stromal-associated
fibroblasts.

SegTraQ v0.0.8 runs all modules, with these settings:
- transcript quality filtering disabled, because bins carry no quality values
- border ring of the border admixture score set to 0.3 instead of 0.2 times
  the cell radius

## Layout

```text
05_sequencing_based/
  pipeline/    Snakefile, config.yaml, profile/, envs/, scripts/
  notebooks/   fig5.ipynb, ed_fig11_visium_hd_contamination.ipynb
```

All outputs go to `../data/05_sequencing_based/`. `../data` is a symlink to
`/g/huber/projects/SegTraQ`:

```text
data/05_sequencing_based/
  Visium_HD_Human_Ovarian_Cancer_FF/
    *_binned_outputs.tar.gz, ...       downloads; binned_outputs/, segmented_outputs/, spatial/ after extraction
    sdata/
      visium_prepared.zarr             Space Ranger output with bins converted to transcripts
      proseg_raw.zarr                  Proseg output
      proseg_prepared.zarr             Proseg in the Visium coordinate system, with the H&E image and the nuclei
      {visium,proseg}_eval.zarr        duplicated gene symbols removed
      {visium,proseg}_segtraq.zarr     SegTraQ-annotated objects (used by the notebooks)
  17k_Ovarian_Cancer_scFFPE/           reference download and reference.h5ad
  archives/segtraq_Visium_HD_Human_Ovarian_Cancer_FF.zip
  figures/                             fig5_{a..f}.{png,svg}, ed_fig11_visium_hd_contamination.{png,svg}
```

## 1. Run the pipeline

This needs:
- Snakemake 9 with `snakemake-executor-plugin-slurm`
- the Proseg v3 binary on the `PATH` as `proseg_v3` (`proseg.executable` in
  `config.yaml`)

Resources are set in `pipeline/profile/config.yaml`. The SegTraQ jobs request
1 TB on `bigmem`.

```bash
cd pipeline
snakemake -n --profile profile   # dry run
snakemake --profile profile
```

Steps:
1. Download the Visium HD files read by spatialdata-io and Proseg, plus the
   scFFPE count matrix and cell type annotation. Extract the archives.
2. `prepare_reference.py` builds the annotated reference (`reference.h5ad`).
3. `prepare_visium.py` reads the Space Ranger output with spatialdata-io
   (2 µm bins, cell and nucleus segmentation). It then converts the bins to
   transcripts with `segtraq.bins_to_transcripts`.
4. `run_proseg` runs Proseg in a temporary working directory, because Proseg
   writes debug files to its working directory. `prepare_proseg.py` then:
   - uses the observed (bin-centroid) transcript positions; Proseg's
     repositioned ones are kept as `repositioned_x/y/z`
   - converts the coordinates to the Visium pixel coordinate system
   - adds the H&E image and the Space Ranger nuclei
5. `prepare_evaluation_data.py` removes gene symbols that are duplicated in the
   Proseg output (Proseg reports genes by symbol only) from both objects.
6. `run_segtraq.py` runs SegTraQ (`run_all`) on each segmentation.
7. `package_segtraq_zarrs.py` zips the two SegTraQ objects with a `README.txt`
   into `archives/` for publication.

`crop` in `config.yaml` restricts both objects to a region, for testing. The
manuscript uses the whole section.

## 2. Make the figures

Use the notebook environment `segtraq_notebooks`, created from
`01_simulation_analysis/pipeline/envs/segtraq.yaml`; it runs the notebooks of all chapters. Create it
once (skip the first line if it already exists):

```bash
mamba env create -n segtraq_notebooks -f ../../01_simulation_analysis/pipeline/envs/segtraq.yaml   # once
conda activate segtraq_notebooks
cd ../notebooks
jupyter nbconvert --to notebook --execute --inplace fig5.ipynb ed_fig11_visium_hd_contamination.ipynb
```

| Figure | Notebook |
|---|---|
| Fig. 5 (one file per panel, a–f) | `fig5.ipynb` |
| Ext. Data Fig. 11: sources of contamination and summary of SegTraQ metrics | `ed_fig11_visium_hd_contamination.ipynb` |

The notebooks read `../../data/05_sequencing_based/`. The `SEGTRAQ_SEQ_DATA`
environment variable overrides this folder.

## Notes

- Proseg keeps all bin counts in Visium HD mode. Both objects contain the
  same 839,491,741 transcripts, so the unassigned percentages (15.3% vs
  0.6%) are directly comparable.
- Fig. 5f and the Results text disagree on the bin with the most transcripts.
  The text says Proseg has higher marker balanced accuracy and lower RCTD
  contamination "in all but the bin with the most transcripts". In that bin
  (8,056–140,770 transcripts per cell), Proseg is still nominally better on
  both metrics, but only by a tiny margin, well within the confidence bands:

  | Metric | Visium HD | Proseg |
  |---|---|---|
  | marker balanced accuracy | 0.4964 | 0.4970 |
  | RCTD contamination | 0.4482 | 0.4478 |

  "Similar in the bin with the most transcripts" describes it more accurately.
- Fig. 5 uses different method colours from Extended Data Fig. 11 and Fig. 4:
  - Fig. 5: Visium HD `#cca02b`, Proseg `#0072b2`
  - Ext. Data Fig. 11 and Fig. 4: default segmentation `#635F4A`, Proseg `#EB6E23`
