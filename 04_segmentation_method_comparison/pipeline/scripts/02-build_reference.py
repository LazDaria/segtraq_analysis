#!/usr/bin/env python3
"""Python replacement for 00-convert_h5ad_to_sce.R + fallback branch of 02-build_reference.R."""

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def read_gene_panel(path):
    with open(path) as handle:
        panel = json.load(handle)
    genes = [target["type"]["data"]["name"] for target in panel["payload"]["targets"]]
    return list(dict.fromkeys(genes))


def gene_means(x):
    """Mean over cells for an AnnData-shaped matrix (cells x genes)."""
    if sparse.issparse(x):
        return np.asarray(x.mean(axis=0)).ravel()
    return np.asarray(x).mean(axis=0)


def mean_by_celltype(expr, celltypes, levels):
    means = []
    celltypes = np.asarray(celltypes)
    for level in levels:
        means.append(gene_means(expr[celltypes == level, :]))
    return np.vstack(means)


def manual_marker_list(expr, celltypes, levels, genes, marker_type, fraction):
    means = mean_by_celltype(expr, celltypes, levels)
    genes = np.asarray(genes, dtype=object)
    marker_list = {}
    for i, level in enumerate(levels):
        values = means[i]
        if marker_type == "positive":
            # R quantile() default type=7 == NumPy method='linear'.
            cutoff = np.quantile(values, 1 - fraction, method="linear")
            mask = (values >= cutoff) & (values > 0)
        else:
            cutoff = np.quantile(values, fraction, method="linear")
            mask = values <= cutoff
        marker_list[level] = genes[mask].tolist()

    if marker_type == "positive" and marker_list:
        common_cutoff = int(np.ceil(len(marker_list) / 3))
        counts = {}
        for markers in marker_list.values():
            for gene in markers:
                counts[gene] = counts.get(gene, 0) + 1
        common = {gene for gene, n in counts.items() if n >= common_cutoff}
        marker_list = {
            ct: [gene for gene in markers if gene not in common]
            for ct, markers in marker_list.items()
        }
    return marker_list


def marker_matrix(marker_list, celltypes, genes):
    out = pd.DataFrame(0, index=celltypes, columns=genes, dtype=np.int64)
    gene_set = set(genes)
    for ct in celltypes:
        selected = [g for g in marker_list.get(ct, []) if g in gene_set]
        out.loc[ct, selected] = 1
    return out


adata = ad.read_h5ad(snakemake.input.h5ad)
if not adata.var_names.is_unique:
    raise ValueError("Feature names must be unique")
if not adata.obs_names.is_unique:
    raise ValueError("Cell barcodes must be unique")

celltype_column = snakemake.params.celltype_column
if celltype_column not in adata.obs:
    raise ValueError(f"Missing adata.obs[{celltype_column!r}]")

panel_genes = read_gene_panel(snakemake.input.gene_panel)
reference_symbols = np.asarray(adata.var_names.astype(str))
selected_cols = []
selected_panel_genes = []

# The supplied R script had gene_map=NULL, so matching is exact.
for panel_gene in panel_genes:
    idx = np.flatnonzero(reference_symbols == panel_gene)
    if idx.size == 0:
        continue
    if idx.size > 1:
        # Defensive equivalent of the R duplicate-symbol handling.
        duplicate_means = gene_means(adata.X[:, idx])
        idx = np.asarray([idx[int(np.argmax(duplicate_means))]])
    selected_cols.append(int(idx[0]))
    selected_panel_genes.append(panel_gene)

if not selected_cols:
    raise ValueError("No Xenium panel genes matched the reference")

adata = adata[:, selected_cols].copy()
adata.var_names = pd.Index(selected_panel_genes)

keep = adata.obs[celltype_column].notna() & (adata.obs[celltype_column].astype("string") != "")
if "has_annotation" in adata.obs:
    keep &= adata.obs["has_annotation"].fillna(False).astype(bool)
adata = adata[keep.to_numpy(), :].copy()

celltypes = adata.obs[celltype_column].astype(str).to_numpy()
levels = sorted(pd.unique(celltypes).tolist())
ct_idx = {ct: i for i, ct in enumerate(levels)}

rng = np.random.RandomState(int(snakemake.params.random_seed))
selected = []
max_cells = int(snakemake.params.max_cells_per_celltype)
for level in levels:
    idx = np.flatnonzero(celltypes == level)
    selected.extend(rng.choice(idx, size=min(max_cells, len(idx)), replace=False).tolist())
selected = np.sort(np.asarray(selected, dtype=int))

ref_means = mean_by_celltype(adata.X[selected, :], celltypes[selected], levels)
genes = adata.var_names.astype(str).tolist()
ref_data = pd.DataFrame(ref_means, index=levels, columns=genes)
ref_data["ct_idx"] = [ct_idx[ct] for ct in levels]
ref_data["cell_type"] = levels
ref_data["atlas"] = str(snakemake.params.atlas_name)
ref_data = ref_data.loc[:, genes + ["ct_idx", "cell_type", "atlas"]]

Path(snakemake.output.reference).parent.mkdir(parents=True, exist_ok=True)
# R write.csv(..., quote=FALSE, row.names=TRUE) also writes the row names.
ref_data.to_csv(snakemake.output.reference, index=True)

# Reproduce only the manual fallback from the R script. Marker calculation uses
# all annotated cells, while the reference averages use <=2000 cells/cell type.
pos = manual_marker_list(adata.X, celltypes, levels, genes, "positive", 0.25)
neg = manual_marker_list(adata.X, celltypes, levels, genes, "negative", 0.10)
marker_matrix(pos, levels, genes).to_csv(snakemake.output.positive_markers, index=True)
marker_matrix(neg, levels, genes).to_csv(snakemake.output.negative_markers, index=True)
