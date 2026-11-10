"""Evaluate the BIDCell SpatialData output using the common scRNA-seq reference."""
import anndata as ad
import pandas as pd
import scanpy as sc
import spatialdata as sd
import segtraq

sdata = sd.read_zarr(snakemake.input.zarr)
st = segtraq.SegTraQ(
    sdata, points_background_id=0, tables_area_key=None,
    tables_centroid_x_key="x", tables_centroid_y_key="y",
)
adata_ref = ad.read_h5ad(snakemake.input.adata)
st.run_all(
    adata_ref=adata_ref,
    ref_cell_type=snakemake.params.ref_cell_type,
    ref_raw_counts_layer=None,
    volume_kwargs={"run_ovrlpy": True},
    supervised_kwargs={"run_rctd": snakemake.params.run_rctd},
)
adata = st.sdata.tables["table"]
adata.layers["raw"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.tl.pca(adata)
sc.pp.neighbors(adata)
sc.tl.umap(adata)
st.sdata.tables["table"] = adata

# remove this later once you can handle string dtypes in spatialdata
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
