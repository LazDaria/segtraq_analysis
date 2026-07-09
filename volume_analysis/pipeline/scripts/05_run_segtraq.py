import segtraq
import spatialdata as sd
import anndata as ad
from pathlib import Path

sdata_path = Path(snakemake.input.proseg_sdata)
adata_path = Path(snakemake.input.h5ad_file)
output_path = Path(snakemake.output.segtraq_sdata)

sdata = sd.read_zarr(sdata_path)
adata = ad.read_h5ad(adata_path)

st = segtraq.SegTraQ(
    sdata,
    points_cell_id_key="assignment",
    points_background_id=None,
    points_gene_key="gene",
    tables_area_key=None,
    tables_cell_id_key="cell",
    shapes_cell_id_key="cell",
    tables_centroid_x_key="centroid_x",
    tables_centroid_y_key="centroid_y",
)

# baseline
st.run_baseline()
print("Baseline complete.")

# supervised
st.run_supervised(
    adata_ref=adata,
    ref_cell_type="class",
    ref_gene_key="gene_symbol"
)
print("Supervised complete")

# volume
if "with_3d" in sdata_path.parent.name:
    st.run_volume(cell_type_key="transferred_cell_type",
                        similarity_kwargs={"correct_z_drift": False},
                        vsi_kwargs={"n_workers": 30},
                        heterotypic_overlap_kwargs={"shapes_key_list": [f"cell_boundaries_z{z}" for z in range(4)]})
else:
    st.run_volume(cell_type_key="transferred_cell_type",
                        similarity_kwargs={"correct_z_drift": False},
                        vsi_kwargs={"n_workers": 30})
print("Volume complete.")

# point statistics
st.run_point_statistics()
print("Point statistics complete.")

# clustering stability
st.run_clustering_stability()
print("Clustering stability complete.")

st.sdata.write(output_path, overwrite=True)
