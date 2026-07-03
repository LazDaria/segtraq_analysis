#!/usr/bin/env Rscript

library(Seurat)
library(SeuratDisk)

input_rds <- snakemake@input[["rds"]]
output_h5Seurat <- snakemake@output[["h5Seurat"]]
output_h5ad <- snakemake@output[["h5ad"]]

obj <- readRDS(input_rds)
obj <- UpdateSeuratObject(obj)
# storing counts instead of processed data
DefaultAssay(obj) <- "RNA"
obj[["RNA"]] <- CreateAssayObject(
  counts = obj[["RNA"]]@counts
)

SaveH5Seurat(obj, filename = output_h5Seurat)
Convert(output_h5Seurat, dest = "h5ad")
