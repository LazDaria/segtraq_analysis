from spatialdata_io import xenium as read_xenium
import segtraq
import dask.array as da
import anndata as ad
import scanpy as sc

sdata = read_xenium(snakemake.input.xenium, cells_as_circles=False, cells_labels=False, nucleus_labels=False, morphology_mip=False)

sdata.shapes['cell_boundaries'].index.name = 'cell_id'
sdata.shapes['nucleus_boundaries'].index.name = 'cell_id'

st = segtraq.SegTraQ(
    sdata,
    tables_centroid_x_key=None,
    tables_centroid_y_key=None,
    shapes_cell_id_key='cell_id',
    points_background_id="UNASSIGNED",
)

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

st.sdata.write(snakemake.output.zarr)