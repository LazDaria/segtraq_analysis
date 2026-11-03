import spatialdata as sd
import segtraq
import anndata as ad
import scanpy as sc
import pandas as pd

sdata = sd.read_zarr(snakemake.input.zarr)

st = segtraq.SegTraQ(sdata,
                     points_key='transcripts_segger',
                     shapes_key='cell_boundaries_segger',
                     tables_key='table_segger',
                     points_cell_id_key='segger_cell_id',
                     points_z_key=None,
                     points_background_id=None,
                     tables_area_key=None,
                     tables_centroid_x_key=None,
                     tables_centroid_y_key=None,
                     points_qv_key=None)

# Load scRNA-seq data
adata_ref = ad.read_h5ad(snakemake.input.adata)

st.run_all(
    adata_ref=adata_ref,
    ref_cell_type="celltype_major",
    ref_raw_counts_layer="raw",
    supervised_kwargs={"run_rctd": True}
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

def denullify_strings(adata):
    for df_name in ("obs", "var"):
        df = getattr(adata, df_name)
        if isinstance(df.index.dtype, pd.StringDtype):
            df.index = df.index.astype(object)
        for col in df.columns:
            if isinstance(df[col].dtype, pd.StringDtype):
                df[col] = df[col].astype(object)

for name, tbl in st.sdata.tables.items():
    denullify_strings(tbl)

st.sdata.write(snakemake.output.zarr)
