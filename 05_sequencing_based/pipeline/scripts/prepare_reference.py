import scanpy as sc
import pandas as pd

adata = sc.read_10x_mtx(snakemake.params.matrix_dir)

ann = pd.read_csv(
    snakemake.input.annotation,
    index_col="Barcode",
)
adata.obs = adata.obs.join(ann, how="left")

# in there reference we reomve some tumor sub-clusters and merge sub-clusters 
bad_labels = {
    "MT-High, Jun+/Fos+ Tumor Cells",
    "Inflammatory Tumor Cells",
    "VEGFA+ Tumor Cells",
}

adata = adata[
    adata.obs["Cell Annotation"].notna()
    & ~adata.obs["Cell Annotation"].isin(bad_labels)
].copy()

adata.obs["transfer_label"] = adata.obs["Cell Annotation"].replace({
    "Tumor Cells": "Tumor",
    "Malignant Cells Lining Cyst": "Tumor",
    "Tumor Associated Fibroblasts": "Fibroblasts",
    "Stromal Associated Fibroblasts": "Fibroblasts",
})

adata.write_h5ad(snakemake.output[0])