"""Evaluate the prepared Proseg SpatialData store against the common reference."""
import anndata as ad
import scanpy as sc
import segtraq
import spatialdata as sd

sdata = sd.read_zarr(snakemake.input.zarr)
st = segtraq.SegTraQ(
    sdata,
    points_cell_id_key="assignment",
    points_gene_key="gene",
    points_background_id=None,
    tables_cell_id_key="cell",
    tables_area_key=None,
    tables_centroid_x_key="centroid_x",
    tables_centroid_y_key="centroid_y",
    shapes_cell_id_key="cell",
    nucleus_shapes_cell_id_key="cell_id",
)

adata_ref = ad.read_h5ad(snakemake.input.adata)

# run segtraq metrics
st.run_all(
    adata_ref=adata_ref,
    ref_cell_type=snakemake.params.ref_cell_type,
    ref_raw_counts_layer=None,
    volume_kwargs={
        "run_ovrlpy": True,
        "heterotypic_overlap_kwargs": {
            "shapes_key_list": sorted(
                key for key in sdata.shapes if key.startswith("cell_boundaries_z")
            ),
        },
    },
    supervised_kwargs={"run_rctd": snakemake.params.run_rctd}
)

# compute UMAP with scanpy (just for visualization)
adata = st.sdata.tables["table"]
adata.layers["raw"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.tl.pca(adata)
sc.pp.neighbors(adata)
sc.tl.umap(adata)
st.sdata.tables["table"] = adata

st.sdata.write(snakemake.output.zarr)
