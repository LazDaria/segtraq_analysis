from pathlib import Path

import numpy as np
import scanpy as sc
import segtraq
import scvi
import spatialdata as sd
from scipy.sparse import csr_matrix


def _keep_gene(g: str) -> bool:
    g = str(g).upper()
    return not any(g.startswith(p) for p in ("MT-", "RPL", "RPS"))

def _filter_genes(adata):
    keep = [_keep_gene(g) for g in adata.var_names]
    return adata[:, keep].copy()

def _filter_low_count_cells(adata, min_counts=5):
    counts_per_cell = np.asarray(adata.X.sum(axis=1)).ravel()
    keep = counts_per_cell >= min_counts
    return adata[keep].copy()

def main():
    # ---- Snakemake IO ----
    in_zarr = Path(snakemake.input.sdata_zarr)  # noqa: F821
    out_zarr = Path(snakemake.output.out_zarr)  # noqa: F821
    coordinate_system = snakemake.params.coordinate_system  # noqa: F821
    dataset = snakemake.wildcards.dataset  # noqa: F821

    # ---- Load spatialdata ----
    sdata_visium = sd.read_zarr(str(in_zarr))

    # ---- Set up SegTraQ ----
    st_visium = segtraq.SegTraQ( #this computes centroids
        sdata_visium,
        images_key=f"{dataset}_hires_image",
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
    )

    print("Created and validated SegTraQ objects.")

    # ---- Remove NaN centroid cells ----
    adata = st_visium.sdata[st_visium.tables_key]
    if {"centroid_x", "centroid_y"}.issubset(adata.obs.columns):
        nan_cells = adata.obs.loc[adata.obs[["centroid_x", "centroid_y"]].isna().any(axis=1), "cell_id"].tolist()
        if nan_cells:
            st_visium.filter_cells(col="cell_id", func=lambda s: ~s.isin(nan_cells))

    # ---- Remove unwanted genes (MT-, RPL, RPS) ----
    adata = st_visium.sdata[st_visium.tables_key]
    adata = _filter_genes(adata)

    # ---- Remove low-count cells for ResolVI ----
    adata = _filter_low_count_cells(adata, min_counts=5)

    st_visium.sdata.tables[st_visium.tables_key] = adata

    print("Preprocessing of table done.")

    # ---- ResolVI ----
    adata_temp = adata.copy()
    adata_temp.layers["counts"] = adata_temp.X.copy()
    adata_temp.obsm['X_spatial'] = adata_temp.obs[['centroid_x', 'centroid_y']].values
    scvi.external.RESOLVI.setup_anndata(adata_temp, labels_key=None, layer="counts")
    model = scvi.external.RESOLVI(adata_temp)
    model.train(max_epochs=100)
    samples_corr = model.sample_posterior(
        model=model.module.model_corrected,
        return_sites=['px_rate'],
        summary_fun={"post_sample_q50": np.median},  # or q25 for stronger correction
    )

    corrected_counts = np.rint(samples_corr["post_sample_q50"]["px_rate"]).astype(int)
    print("Resolvi done.")

    st_visium.sdata.tables[st_visium.tables_key].X = csr_matrix(corrected_counts)
    st_visium.sdata.tables[st_visium.tables_key].layers["resolvi_corrected"] = csr_matrix(samples_corr["post_sample_q50"]["px_rate"])
    print("Table written back to SpatialData object.")

    # ---- Write output SpatialData ----
    st_visium.sdata.write(str(out_zarr), overwrite=True)

if __name__ == "__main__":
    main()