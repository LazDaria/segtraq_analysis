# Volume analysis

Code for the manuscript section *"SegTraQ quantifies segmentation quality in
tissues with vertical cell overlap"*: Fig. 2 and Extended Data Fig. 7.

The Xenium Mouse Brain dataset (fresh frozen, multi-section 1; 248-gene panel)
is segmented with Proseg v3.2.0 using default parameters, which include
transcript repositioning and 4 z layers. Cell types are transferred from the
Allen Brain Cell Atlas WMB-10Xv3 reference. SegTraQ runs on:

| Segmentation | Description |
|---|---|
| 3D | Proseg cells in z layers 0–3 |
| 2D (proj.) | transcripts that Proseg assigned in 3D, reassigned to the 2D Proseg polygon containing them |
| 2D (proj. all) | all transcripts reassigned to the 2D Proseg polygons |

## Layout

```text
02_volume_analysis/
  pipeline/     Snakemake workflow: download, reference, Proseg, SpatialData, projections, SegTraQ
  notebooks/    one notebook per figure
```

All outputs go to `../data/02_volume_analysis/`. `../data` is a symlink to
`/g/huber/projects/SegTraQ`:

```text
data/02_volume_analysis/
  Xenium_Mouse_Brain/                 Xenium outputs, xenium_mouse_brain.zarr
    proseg_output/
      with_repositioning_with_3d/     Proseg output, *_full.zarr, *_segtraq.zarr (3D)
      projected_2d/with_repositioning/  *_segtraq_projected_2d.zarr, *_segtraq_projected_2d_all.zarr
  scRNAseq_Mouse_Brain/               Allen reference (mouse_brain_final.h5ad)
  archives/                           segtraq_volume_{3d,2d_proj,2d_proj_all}.zip (about 19 GB each)
  figures/                            fig2_{a,b,c,d,e-i}.{png,svg}, ed_fig7_volume_projections.{png,svg}
```

## 1. Run the pipeline

This needs Snakemake 9 with `snakemake-executor-plugin-slurm`, plus the Proseg
v3 binary on the `PATH` as `proseg_v3`; the `run_proseg` rule has no conda
environment. Resources are set per rule in `pipeline/profile/config.yaml`.

```bash
cd pipeline
snakemake -n --profile profile   # dry run
snakemake --profile profile
```

`scripts/08_package_segtraq_zarrs.py` zips each of the three
SegTraQ-annotated objects (3D, 2D proj., 2D proj. all) with a `README.txt`
into `archives/` for publication. There is one archive per object so that
each file stays below common upload limits (e.g. Zenodo's 50 GB per file).
Entries are stored uncompressed because zarr chunks are already compressed.

## 2. Make the figures

Use the notebook environment `segtraq_notebooks`, created from
`01_simulation_analysis/pipeline/envs/segtraq.yaml`; it runs the notebooks of all chapters. Create it
once (skip the first line if it already exists):

```bash
mamba env create -n segtraq_notebooks -f ../../01_simulation_analysis/pipeline/envs/segtraq.yaml   # once
conda activate segtraq_notebooks
cd ../notebooks
jupyter nbconvert --to notebook --execute --inplace fig2.ipynb ed_fig7_volume_projections.ipynb
```

| Figure | Notebook | Data |
|---|---|---|
| Fig. 2 | `fig2.ipynb` | 3D |
| Ext. Data Fig. 7: volume metrics for 3D vs. projected assignment | `ed_fig7_volume_projections.ipynb` | 3D, 2D (proj.), 2D (proj. all) |

`fig2.ipynb` saves Fig. 2 as separate blocks (a, b, c, d and e–i), which are
arranged into the figure outside the notebook. Setting the
`SEGTRAQ_VOLUME_DATA` environment variable points the notebooks at a
different output directory.

## Notes

- `scripts/05_run_segtraq.py` runs SegTraQ's baseline, supervised and volume
  modules, as described in Methods.
- `scripts/01_create_reference.py` samples at most 500 cells per Allen
  subclass, and cell types are transferred at the class level. Methods do not
  mention the subsampling.
