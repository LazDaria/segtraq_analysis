import segtraq
import spatialdata as sd
import scanpy as sc
import anndata as ad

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
    "control_genes": (),
    "inplace": True,
}
st = segtraq.SegTraQ(sdata, images_key=None, points_cell_id_key='cell_ID', points_z_key='z_raw', points_gene_key='target', 
                     shapes_cell_id_key='cellID', points_background_id=0, tables_cell_id_key='cell_ID',
                     nucleus_shapes_key=None, tables_area_key=None, tables_centroid_x_key=None, tables_centroid_y_key=None,
                     filter_kwargs=filter_kwargs)

# reading the reference RNAseq dataset
adata_ref = ad.read_h5ad('../pipeline/data/rna_seq/lund_adenocarcinoma_scrnaseq.h5ad')
# setting the var names to the gene symbols
adata_ref.var_names = adata_ref.var['gene_symbol'].values

# running methods
# for now excluding methods where we need nuclear masks or transferred labels
st.run_baseline()

# this fails for some samples
try:
    st.run_clustering_stability()
except:
    print(f"Skipping computation of clustering stability for {input_path}")
    
st.vl.similarity_top_bottom()

# RS
try:
    # we don't have nucleus shapes, so we just compute this one
    st.rs.border_admixture_score(n_boot=1)
except ValueError:
    # there is one sample where we cannot do this with the default parameters
    print(f"Skipping computation of border/center/nhood similarity for {input_path}")
    
# PS
st.ps.distance_to_centroid()
st.ps.distance_to_membrane()
st.ps.membrane_distance_skewness()

# SP
st.run_supervised(adata_ref=adata_ref, ref_cell_type="author_cell_type_level_1")

# compute UMAP with scanpy (just for visualization)
adata = st.sdata.tables['table']
adata.layers['raw'] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.tl.pca(adata)
sc.pp.neighbors(adata)
sc.tl.umap(adata)
st.sdata.tables['table'] = adata

# write result to zarr
st.sdata.write(output_path)
