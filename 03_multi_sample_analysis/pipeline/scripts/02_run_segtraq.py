import os
import shutil
import atexit
import tempfile

# numba caches compiled functions next to the installed package (the shared conda env); parallel jobs
# writing there at once fail on NFS. Give every process its own fresh cache dir, overriding any
# value inherited from the environment. Must run before anything imports numba.
_numba_cache = tempfile.mkdtemp(prefix="numba-cache-", dir=os.environ.get("TMPDIR") or None)
os.environ["NUMBA_CACHE_DIR"] = _numba_cache
atexit.register(shutil.rmtree, _numba_cache, ignore_errors=True)

import segtraq
import spatialdata as sd
import scanpy as sc
import anndata as ad
import pandas as pd

#ad.settings.allow_write_nullable_strings = True

input_path = snakemake.input.zarr_path
rna_ref_path = snakemake.input.rna_ref_path
output_path = snakemake.output.zarr_path

# reading data
sdata = sd.read_zarr(input_path)

# putting into a segtraq object
filter_kwargs = {
    "min_qv": None,
    "control_prefixes": (
        "NegControlProbe_",
        "antisense_",
        "NegControlCodeword",
        "BLANK_",
        "Blank-",
        "NegPrb",
        "DeprecatedCodeword_",
        "UnassignedCodeword_",
        "Intergenic_Region_",
    ),
    "inplace": True,
}
st = segtraq.SegTraQ(sdata, images_key=None, points_cell_id_key='cell_ID', points_z_key='z_raw', points_gene_key='target', 
                     shapes_cell_id_key='cellID', points_background_id=0, tables_cell_id_key='cell_ID',
                     nucleus_shapes_key=None, tables_area_key=None, tables_centroid_x_key=None, tables_centroid_y_key=None,
                     filter_kwargs=filter_kwargs)

# reading the reference RNAseq dataset
adata_ref = ad.read_h5ad(rna_ref_path)

# running methods
st.run_all(adata_ref=adata_ref, ref_cell_type="author_cell_type_level_1", ref_gene_key="gene_symbol", supervised_kwargs={"run_rctd":True})

# compute UMAP with scanpy (just for visualization)
adata = st.sdata.tables['table']
adata.layers['raw'] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.tl.pca(adata)
sc.pp.neighbors(adata)
sc.tl.umap(adata)
st.sdata.tables['table'] = adata

for table in st.sdata.tables.values():
    for df in (table.obs, table.var):
        if isinstance(df.index.dtype, pd.StringDtype):
            df.index = df.index.astype(object)
        for col in df.columns:
            if isinstance(df[col].dtype, pd.StringDtype):
                df[col] = df[col].astype(object)

# write result to zarr
st.sdata.write(output_path)