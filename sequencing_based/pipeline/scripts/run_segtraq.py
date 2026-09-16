from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import segtraq
import spatialdata as sd


def _keep_gene(g: str) -> bool:
    g = str(g).upper()
    return not any(g.startswith(p) for p in ("MT-", "RPL", "RPS"))


def _filter_genes(adata):
    keep = [_keep_gene(g) for g in adata.var_names]
    return adata[:, keep].copy()


def main():
    # ---- Snakemake IO ----
    in_zarr = Path(snakemake.input.sdata_zarr)  # noqa: F821
    out_zarr = Path(snakemake.output.out_zarr)  # noqa: F821

    sc_matrix_dir = Path(snakemake.params.sc_matrix_dir)  # noqa: F821
    sc_annotation_csv = Path(snakemake.input.sc_annotation_csv)  # noqa: F821

    dataset = snakemake.wildcards.dataset  # noqa: F821

    # ---- Load spatialdata ----
    sdata_visium = sd.read_zarr(str(in_zarr))

    # ---- Set up SegTraQ ----
    st_visium = segtraq.SegTraQ(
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
    adata_q = st_visium.sdata[st_visium.tables_key]
    if {"centroid_x", "centroid_y"}.issubset(adata_q.obs.columns):
        nan_cells = adata_q.obs.loc[adata_q.obs[["centroid_x", "centroid_y"]].isna().any(axis=1), "cell_id"].tolist()
        if nan_cells:
            st_visium.filter_cells(col="cell_id", func=lambda s: ~s.isin(nan_cells))

    # ---- Remove unwanted genes (MT-, RPL, RPS) ----
    adata_q = st_visium.sdata[st_visium.tables_key]
    adata_q = _filter_genes(adata_q)
    st_visium.sdata.tables[st_visium.tables_key] = adata_q.copy()

    # ---- Preprocess query table for downstream steps ----
    adata_q = st_visium.sdata.tables[st_visium.tables_key]
    adata_q.layers["counts"] = adata_q.X.copy()
    sc.pp.normalize_total(adata_q, inplace=True)
    sc.pp.log1p(adata_q)
    #Remove zero-count cells??
    
    sc.pp.highly_variable_genes(adata_q, flavor="seurat", n_top_genes=2000, inplace=True)
    sc.pp.pca(adata_q, n_comps=50, use_highly_variable=True, svd_solver="arpack")
    sc.pp.neighbors(adata_q)
    sc.tl.umap(adata_q)

    print("Preprocessing of query table done.")

    # ---- Load reference scRNAseq ----
    adata_ref = sc.read_10x_mtx(str(sc_matrix_dir))
    adata_ref.var_names_make_unique()

    ann = pd.read_csv(sc_annotation_csv)
    ann = ann.set_index("Barcode")

    adata_ref.obs = adata_ref.obs.join(ann, how="left")

    # ---- Preprocess reference table for downstream steps ----
    adata_ref.layers["counts"] = adata_ref.X.copy()
    adata_ref = _filter_genes(adata_ref)
    sc.pp.normalize_total(adata_ref, inplace=True)
    sc.pp.log1p(adata_ref)
    sc.pp.highly_variable_genes(adata_ref, flavor="seurat", n_top_genes=2000, inplace=True)
    sc.pp.pca(adata_ref, n_comps=50, use_highly_variable=True, svd_solver="arpack")
    sc.pp.neighbors(adata_ref)

    # Remove unwanted types
    bad = {"MT-High, Jun+/Fos+ Tumor Cells", "Inflammatory Tumor Cells", "VEGFA+ Tumor Cells",}

    adata_ref = adata_ref[
        adata_ref.obs["Cell Annotation"].notna()
        & ~adata_ref.obs["Cell Annotation"].isin(bad)
    ].copy()

    # Create transfer label
    adata_ref.obs["transfer_label"] = adata_ref.obs["Cell Annotation"].replace(
        {
            "Tumor Cells": "Tumor",
            "Malignant Cells Lining Cyst": "Tumor",
            "Tumor Associated Fibroblasts": "Fibroblasts",
            "Stromal Associated Fibroblasts": "Fibroblasts",
        }
    )

    print("Preprocessing of reference data done.")

    # ---- Label transfer ----
    st_visium.run_label_transfer(
        adata_ref,
        ref_cell_type="transfer_label",
        inplace=True,
        ref_ensemble_key=None,
        query_ensemble_key=None,
        tx_max=np.inf,
        use_hvg=True,
    )

    print("Label transfer done")

    # ---- Baseline ----
    st_visium.run_baseline()

    print("Baseline done.")

    # ---- Clustering stability ----
    st_visium.run_clustering_stability(use_hvg=True)

    print("Clustering stability done.")

    # ---- Region similarity ----
    st_visium.run_region_similarity()

    print("Region similarity done.")

    # ---- Supervised ----
    adata_q = st_visium.sdata.tables[st_visium.tables_key]
    common_genes = adata_q.var_names[adata_q.var_names.isin(adata_ref.var_names)]

    adata_ref = adata_ref[:, common_genes]

    markers = segtraq.markers_from_reference(
        adata_ref,
        cell_type_key="transfer_label",
    )

    print("Markers identified.")

    st_visium.run_supervised(markers=markers, cell_type_key="transferred_cell_type")

    print("Supervised module done.")

    # ---- Point statistics ----
    st_visium.run_point_statistics()

    print("Point statistics done.")

    # ---- Write output SpatialData ----
    st_visium.sdata.write(str(out_zarr), overwrite=True)


if __name__ == "__main__":
    main()