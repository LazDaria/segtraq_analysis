import os
import tempfile

# Numba caches compiled functions next to the package by default; the two SegTraQ jobs run in parallel
# and a shared cache on network storage can fail with "Stale file handle". Use a job-local cache.
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.environ.get("TMPDIR", tempfile.gettempdir()), "numba-cache"))

import scanpy as sc
import spatialdata as sd
import segtraq


method = snakemake.wildcards.method
dataset = snakemake.wildcards.dataset

sdata = sd.read_zarr(snakemake.input.sdata)
reference = sc.read_h5ad(snakemake.input.reference)

segtraq.settings.n_jobs = snakemake.threads


if method == "visium":
    st = segtraq.SegTraQ(
        sdata,
        images_key=f"{dataset}_lowres_image",
        tables_key="cell_segmentations",
        tables_cell_id_key="cell_id",
        tables_area_key=None,
        tables_centroid_x_key=None,
        tables_centroid_y_key=None,
        points_key="transcripts",
        points_cell_id_key="cell_id",
        points_background_id="UNASSIGNED",
        points_x_key="x",
        points_y_key="y",
        points_z_key=None,
        points_gene_key="feature_name",
        shapes_key=f"{dataset}_cell_segmentations",
        shapes_cell_id_key="cell_id",
        nucleus_shapes_key=f"{dataset}_nucleus_segmentations",
        nucleus_shapes_cell_id_key="cell_id",
        filter_kwargs={"min_qv": None, "control_prefixes": ["DEPRECATED_"]},  # no quality values in Visium HD; drop deprecated probes
    )

else:
    st = segtraq.SegTraQ(
        sdata,
        images_key="morphology_focus",
        tables_key="table",
        tables_cell_id_key="cell",
        tables_area_key=None,
        tables_centroid_x_key=None,
        tables_centroid_y_key=None,
        points_key="transcripts",
        points_cell_id_key="assignment",
        points_background_id=None,
        points_x_key="x",
        points_y_key="y",
        points_z_key=None,
        points_gene_key="gene",
        shapes_key="cell_boundaries",
        shapes_cell_id_key="cell",
        nucleus_shapes_key="nucleus_boundaries",
        filter_kwargs={"min_qv": None, "control_prefixes": ["DEPRECATED_"]},  # no quality values in Visium HD; drop deprecated probes
    )

st.run_all(
    adata_ref=reference,
    ref_cell_type="transfer_label",
    region_similarity_kwargs={
        "border_admixture_score_kwargs": {
            # Use 0.3 as otherwise the border contains too few bins.
            # This is specific to sequencing-based data where cells are
            # obtained by expanding nuclear masks.
            "border_fraction_of_radius": 0.3,
        }
    },
    supervised_kwargs={
        "run_rctd": True
    }
)

st.sdata.write(snakemake.output[0], overwrite=True)