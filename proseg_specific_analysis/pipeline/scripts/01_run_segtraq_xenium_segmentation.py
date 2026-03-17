import segtraq
import pandas as pd
import anndata as ad
import tifffile as tiff
import numpy as np
import geopandas as gpd
import spatialdata as sd
import gzip
import shapely
import json
import spatialdata_io
import scanpy as sc

from pathlib import Path
from scipy.sparse import csr_matrix
from spatialdata.transformations import (
    get_transformation,
    set_transformation,
)


xenium_path = Path(snakemake.input.xenium_path)
output_path = Path(snakemake.output.zarr_path)

sdata = spatialdata_io.xenium(
    xenium_path, cells_as_circles=False, cells_labels=False, nucleus_labels=False, morphology_mip=False
)

nuc_boundaries = sdata.shapes["nucleus_boundaries"].reset_index()
nuc_boundaries.columns = ['cell_id', 'geometry']
sdata.shapes["nucleus_boundaries"] = nuc_boundaries

cell_boundaries = sdata.shapes["cell_boundaries"].reset_index()
cell_boundaries.columns = ['cell_id', 'geometry']
sdata.shapes["cell_boundaries"] = cell_boundaries

# putting everything into a segtraq object
st = segtraq.SegTraQ(
    sdata,
    tables_centroid_x_key=None,
    tables_centroid_y_key=None,
    points_background_id="UNASSIGNED",
)

# running methods
# excluding methods where we need transferred labels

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

# RS
st.run_region_similarity()
    
# PS
st.ps.distance_to_centroid()
st.ps.distance_to_membrane()
st.ps.membrane_distance_skewness()

# write result to zarr
st.sdata.write(output_path)

