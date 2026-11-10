import anndata as ad
from pathlib import Path
from abc_atlas_access.abc_atlas_cache.abc_project_cache import AbcProjectCache

merged_h5ad = Path(snakemake.input.h5ad_file)
ref_path = Path(snakemake.input.h5ad_file).parent
out_path = Path(snakemake.output.h5ad_file_final)

cache = AbcProjectCache.from_cache_dir(ref_path)

# load merged object
adata = ad.read_h5ad(merged_h5ad)

# load Allen gene metadata
gene = cache.get_metadata_dataframe(
    directory="WMB-10X",
    file_name="gene",
)

print(gene.head())
print(gene.columns)

gene = gene.set_index("gene_identifier")

adata.var["gene_symbol"] = gene.reindex(adata.var_names)["gene_symbol"].values

print("Missing gene symbols:", adata.var["gene_symbol"].isna().sum())

adata.write_h5ad(out_path)