import segtraq
import spatialdata as sd
import scanpy as sc

input_path = snakemake.input.zarr_path
output_path = snakemake.output.zarr_path

# reading data
sdata = sd.read_zarr(input_path)

# putting into a segtraq object
st = segtraq.SegTraQ(sdata, images_key=None, points_cell_id_key='cell_ID', points_z_key='z_raw', points_gene_key='target', 
                     shapes_cell_id_key='cellID', points_background_id=0, tables_cell_id_key='cell_ID',
                     nucleus_shapes_key=None, tables_area_key=None, tables_centroid_x_key=None, tables_centroid_y_key=None)

# running methods
# for now excluding methods where we need nuclear masks or transferred labels
# BL
st.run_baseline()

# CS
adata = st.sdata.tables['table']
sc.pp.neighbors(adata)
st.run_clustering_stability()

# VL
st.vl.similarity_top_bottom()

# PS
st.ps.distance_to_centroid()
st.ps.distance_to_membrane()
st.ps.membrane_distance_skewness()

# write result to zarr
st.sdata.write(output_path)
