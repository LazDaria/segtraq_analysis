# BIDCell Xenium breast pipeline — no Cellpose and no DAPI maximum projection

This compact Snakemake workflow runs BIDCell on **GSE311609 / GSM9509160**
(`breast_breast_B2_B2`) using **Xenium nuclear boundaries as the seeds**.
It does not call Cellpose, generate a DAPI maximum-intensity projection, or
write `preprocessed/dapi_2d.tif`.

## Pipeline

1. Download the selected Xenium GEO files and Janesick reference inputs.
2. Convert `transcripts.parquet` to a compressed CSV and build the reference.
3. Rasterize `nucleus_boundaries.parquet` into `breast_output/nuclei_xenium.tif`.
   The mask dimensions come from **metadata** in `morphology.ome.tif` (no
   image pixels are loaded), plus the original four bottom-padding rows.
   The mask uses **0 as background** and **unique positive integer IDs**.
   A `nuclei_xenium_id_map.csv` file preserves the source Xenium cell IDs.
4. Generate BIDCell transcript maps/patches, nuclear expression profiles and
   nuclear cell-type preannotations using **the external nuclear TIFF**.
5. Train BIDCell, predict cell boundaries, combine predictions and postprocess.
6. Build the cell-gene matrix, calculate centroids and export `bidcell.zarr`.

The original morphology TIFF is still downloaded because it is used to obtain
nuclear-mask dimensions; the downstream SpatialData export also loads Xenium
morphology using `spatialdata_io.xenium`. It is **not** projected.

## Configuration

- Edit `config/config.yaml` (`paths.work_root` points to scratch storage).
- The original `config/xenium_breast.yaml` **0.2125 µm/pixel** resolution,
  model, patch size, training parameters and reference settings are preserved.
- `preprocessing.nuclei_pad_bottom: 4` reproduces the original image dimension
  padding, without creating a separate DAPI image.
- All nuclear seeds come from Xenium nuclear *boundary polygons*; the
  GEO sample does not supply the exact `cells.zarr.zip/masks/0` pixel masks.
  Small rasterization differences at boundaries are expected.

## Execute

```bash
snakemake -n --software-deployment-method conda
snakemake --profile profiles/slurm --software-deployment-method conda
```

For older Snakemake versions, use your existing `--use-conda` syntax.

To run only mask preparation, you can target
`<work_root>/breast_output/nuclei_xenium.tif` directly. Check the nuclear
mask alignment with the original Xenium morphology before running the entire
GPU workflow. No DAPI maximum projection is generated.

## Rerunning after an earlier Cellpose experiment

The mask is saved as `nuclei_xenium.tif` rather than overwriting an old
`nuclei.tif`. The workflow's `04-run_bidcell.py` deletes any cached
`cell_gene_matrices/nuclei/expr_mat.csv` before re-annotating and training
with the new nuclear seeds. Keep output directories separate from your
original BIDCell run to prevent mixing results and intermediate files.

## Remaining files

- `Snakefile`, `config/`, `profiles/slurm/`: workflow, settings and HPC profile
- `workflow/scripts/`: only scripts used by Snakemake
- `workflow/envs/`: runtime environments needed by those scripts
- `tests/test_prepare_xenium_nuclei.py`: small synthetic rasterization test

Removed: `03-maximum_projection.py`, `00-download_xenium_5k.py`,
`profiles/slurm/config_5k.yaml`, the unused 3 MB visualization notebook,
and the Snakemake maximum-projection rule/resources. `cellpose` may still be
installed as a transitive dependency of the BIDCell package itself, but this
pipeline **never invokes its segmentation**.

## Validation

Run the fast converter test with `pytest -q tests/test_prepare_xenium_nuclei.py`.
This does not exercise the full GPU or real GEO dataset workflow.
