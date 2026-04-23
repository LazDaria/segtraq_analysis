import segtraq
import spatialdata as sd
import scanpy as sc
import ovrlpy
import anndata as ad

def run_ovrlpy(sdata, points_gene_key="target", n_workers=8):
    coordinate_df = sdata["transcripts"].compute()
    coordinate_df = coordinate_df.rename(columns={points_gene_key: "gene"})
    coordinate_df = coordinate_df.rename(columns={"z_raw": "z"})
    coordinate_df = coordinate_df[["gene", "x", "y", "z"]]
    coordinate_df["z"] = coordinate_df["z"] - coordinate_df["z"].min()
    ovrlpy_sdata = ovrlpy.Ovrlp(coordinate_df, n_workers=n_workers, random_state=42)
    ovrlpy_sdata.analyse()
    vsi_map = ovrlpy_sdata.integrity_map
    return vsi_map

input_path = snakemake.input.zarr_path
rna_ref_path = snakemake.input.rna_ref_path
output_path = snakemake.output.zarr_path

# reading data
sdata = sd.read_zarr(input_path)

# putting into a segtraq object
st = segtraq.SegTraQ(sdata, images_key=None, points_cell_id_key='cell_ID', points_z_key='z_raw', points_gene_key='target', 
                     shapes_cell_id_key='cellID', points_background_id=0, tables_cell_id_key='cell_ID',
                     nucleus_shapes_key=None, tables_area_key=None, tables_centroid_x_key=None, tables_centroid_y_key=None)

# reading the reference RNAseq dataset
adata_ref = ad.read_h5ad('../pipeline/data/rna_seq/lund_adenocarcinoma_scrnaseq.h5ad')
# setting the var names to the gene symbols
adata_ref.var_names = adata_ref.var['gene_symbol'].values

# running methods
# for now excluding methods where we need nuclear masks or transferred labels

# excluding control transcripts
st.filter_control_and_low_quality_transcripts(min_qv=None)

# BL
st.run_baseline()

# CS
adata = st.sdata.tables['table']
sc.pp.neighbors(adata)
st.run_clustering_stability()

# VL
st.vl.similarity_top_bottom()
try:
    vsi_map = run_ovrlpy(sdata)
    st.vl.vertical_signal_integrity_per_cell(vsi_map)
except ValueError:
    # for some samples with very low counts, ovrlpy only detects one pseudocell, in that case we skip it
    print(f"Skipping ovrlpy for {input_path}")
    
# RS
try:
    st.rs.similarity_border_neighborhood()
except ValueError:
    # there is one sample where we cannot do this with the default parameters
    print(f"Skipping computation of border/center/nhood similarity for {input_path}")
    
# PS
st.ps.distance_to_centroid()
st.ps.distance_to_membrane()
st.ps.membrane_distance_skewness()

# SP
# label transfer
st.run_label_transfer(
    adata_ref,
    ref_cell_type="author_cell_type_level_1",
    ref_ensemble_key='gene_symbol',
    query_ensemble_key=None
)

adata = st.sdata.tables[st.tables_key]
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# get cell type-specific markers from the reference dataset (common genes only)
common_genes = adata.var_names[adata.var_names.isin(adata_ref.var_names)]
adata_ref = adata_ref[:, adata_ref.var_names.isin(common_genes)].copy()

markers = segtraq.markers_from_reference(
    adata_ref,
    cell_type_key="author_cell_type_level_1",
    mode="de",
    vote_fraction_pos=0.5,
    min_pos_frac=0.1,
    max_neg_frac=0.05,
)

st.run_supervised(markers=markers)

# compute UMAP with scanpy
adata = st.sdata.tables['table']
sc.tl.umap(adata)

# write result to zarr
st.sdata.write(output_path)
