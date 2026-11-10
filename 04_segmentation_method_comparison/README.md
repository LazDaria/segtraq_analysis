# Segmentation method comparison

This workflow compares BIDCell (seeded by Xenium nuclei, without Cellpose),
Segger, Proseg and the supplied Xenium segmentation on GSE311609 / GSM9509160
(`breast_breast_B2_B2`). It owns shared downloads, reference preparation,
SpatialData conversion and SegTraQ evaluation.

## Workflow

1. Download/unpack Xenium files and download the Janesick reference inputs.
2. Build the full annotated scRNA-seq reference, transcript CSV and BIDCell
   reference/positive-marker/negative-marker CSVs.
3. Import `../bidcell_wo_cellpose/Snakefile` as a Snakemake module. Its rules
   prepare nuclear masks, run BIDCell, build a cell-gene matrix and compute
   centroids. Segger and Proseg run as independent branches.
4. Build the common Xenium SpatialData store directly from the GEO parquet,
   HDF5 and morphology files: this deposit does not contain `cells.zarr.zip`.
5. Convert BIDCell, Segger and Proseg outputs using the prepared Xenium store for
   morphology and coordinate metadata. Proseg's native SpatialData is enriched
   with Xenium nuclei, morphology, per-z cell boundaries and original transcript z
   coordinates restored by `transcript_id`.
6. Evaluate all four methods with SegTraQ and the same full scRNA-seq reference.

BIDCell training does not need the Xenium Zarr. Its **conversion** waits for
both the segmentation outputs and the common Xenium Zarr. Changing an export
script therefore does not require retraining BIDCell.

Proseg's native `xenium_<sample>_proseg3.zarr` is preserved. The
`proseg_spatialdata` rule creates `xenium_<sample>_proseg.zarr`, which is then
evaluated by `run_segtraq_proseg`. Conversion uses the SegTraQ environment to
keep its pandas/AnnData table types compatible with evaluation. The prepared
store includes nuclei, enabling nucleus-dependent SegTraQ metrics for Proseg.

All four evaluations enable ovrlpy vertical signal integrity. Proseg additionally
passes its `cell_boundaries_z*` layers for heterotypic overlap. Each method's store
uses `table`, `transcripts` and `cell_boundaries` for its own segmentation, alongside
`morphology_focus` and `nucleus_boundaries`. The Segger converter reuses the prepared
Xenium image and nuclei and restores transcript z by the existing exact one-to-one
`(x, y, feature_name)` join. Its store contains only the Segger segmentation; its
transcript/table cell-ID field remains `segger_cell_id`, and boundary IDs use the
`cell_id` index.

## Configuration and execution

Edit `pipeline/config.yaml`. The default experiment directory is
`/g/huber/projects/CODEX/segtraq/data/20261103_segmentation_method_comparison`:

```text
20261103_segmentation_method_comparison/
  data/
    xenium/
    reference/
      raw/
      prepared/
    preprocessed/
  segmentation_results/
    xenium/
    proseg/
    segger/
    bidcell/
      model_outputs/
      cell_gene_matrices/
      results/                 # published labels, transcripts, matrix and centroids
      *.zarr                   # SpatialData and SegTraQ stores
```

`paths.shared_work_root` is the `data` directory itself. `paths.results_root`
is `segmentation_results`, and `paths.bidcell_work_root` points directly to
its `bidcell` directory. Nuclear masks, BIDCell intermediates and runtime
configurations are written beneath that directory without an extra wrapper
folder. Configuration changes do not move existing files: to reuse an older
run or downloads, place or link them at the new configured paths first.

Run from the `pipeline` directory with Snakemake 9 (validated with 9.6.1),
Conda, and `snakemake-executor-plugin-slurm` for cluster execution:

```bash
cd /home/lazic/src/segtraq_analysis/04_segmentation_method_comparison/pipeline
snakemake -n --profile profile
snakemake --profile profile
```

The profile contains the prefixed BIDCell module resource settings. Adjust
cluster partitions in `pipeline/profile/config.yaml` if needed. Proseg must
be available in the execution environment; the Segger installation rule
uses Pixi and its CUDA 12.1 environment, as in the original workflow.

With `downloads.reuse_existing: true` (the default), a complete set of existing
raw Xenium files and reference downloads is consumed directly. If either set
is incomplete, its download rule is included automatically. Set this option
to `false` to bring complete downloads under Snakemake's normal provenance
checks again. The workflow validates file presence and nonzero sizes before
reusing them; changing a script path alone does not trigger a new download.

## Reusing a completed BIDCell run

Set `bidcell.existing_timestamp` in `pipeline/config.yaml` to the exact
completed run's directory name, for example `2026_11_02_22_19_14`, and keep
`test_epoch` / `test_step` consistent with that run. This selects the CPU-only
`bidcell_reuse_bidcell` rule instead of GPU training. The selected run must
have used the current Xenium nuclear masks, transcript data and model settings.
Leave the value `null` to run training. Inspect the dry-run before submission.
The reuse step is a shell rule: Snakemake tracks its command changes without
repeatedly comparing a Python script's modification time to older symlink targets.

The segmentation module publishes fixed paths under
`<bidcell_work_root>/results/` for `segmentation.tif`,
`transcripts.csv`, `cell_gene_matrix.csv` and `centroids.csv`. Large existing
labels and matrix files are exposed through symlinks. Centroids are separate;
the matrix is not rewritten. The SpatialData adapter checks transcript-derived
counts against the matrix and joins centroids by cell ID. Reference raw counts
are read from `.X`, matching the shared reference builder.

BIDCell model/nuclear defaults remain in `../bidcell_wo_cellpose/config/`;
the comparison config's `bidcell` section overrides its training settings.
The runtime affine template supplies pixel sizes instead of hardcoded export
scales. SpatialData shapes, points and centroids are stored in microns.

## Validation

Run `snakemake --dry-run --profile profile/` from the pipeline directory to check
dependencies. The coordinate/gene join was verified against all 9,608,917 Segger
transcripts in the original export, with no missing or ambiguous matches.
