import spatialdata as sd
import segtraq
import anndata as ad
import scanpy as sc

sdata = sd.read_zarr(snakemake.input.zarr)

st = segtraq.SegTraQ(sdata,
                     shapes_cell_id_key="segger_cell_id",
                     tables_cell_id_key="segger_cell_id",
                     tables_area_key=None)

# Load scRNA-seq data
adata_ref = ad.read_h5ad(snakemake.input.adata)

st.run_baseline()
st.run_clustering_stability(purity_kwargs={"resolution": 0.2}, ari_kwargs={"resolution": 0.2}, connectedness_kwargs={"resolution": [0.2, 0.4, 0.6]}, silhouette_kwargs={"resolution": [0.2, 0.4, 0.6]})
st.run_region_similarity(border_admixture_score_kwargs={'n_boot': 1})
st.run_point_statistics()
st.run_supervised(
    adata_ref=adata_ref,
    ref_cell_type="celltype_major",
    ref_raw_counts_layer="raw"
)
st.run_volume(
    adata_ref=adata_ref,
    ref_cell_type="celltype_major",
    ref_raw_counts_layer="raw"
)

# compute UMAP with scanpy (just for visualization)
adata = st.sdata.tables['table']
adata.layers['raw'] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.tl.pca(adata)
sc.pp.neighbors(adata)
sc.tl.umap(adata)
st.sdata.tables['table'] = adata

sdata.write(snakemake.output.zarr)
