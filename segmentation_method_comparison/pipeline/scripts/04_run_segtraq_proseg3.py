import spatialdata as sd
import pandas as pd
import segtraq
import geopandas as gpd
import gzip
import shapely
import json
import spatialdata_io
import anndata as ad
import scanpy as sc
from spatialdata.transformations import (
    get_transformation,
    set_transformation,
)

def read_geojson_gz(path):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    return gpd.GeoDataFrame.from_features(data["features"])

# reading the xenium sdata
sdata_xenium = spatialdata_io.xenium(
    snakemake.input.xenium, cells_as_circles=False, cells_labels=False, nucleus_labels=False, morphology_mip=False
)

sdata = sd.read_zarr(snakemake.input.zarr)

# renaming transcript coordinates
pts = sdata.points["transcripts"]
pts = pts.rename(
    columns={
        "x": "repositioned_x",
        "y": "repositioned_y",
        "z": "repositioned_z",
        "observed_x": "x",
        "observed_y": "y",
        "observed_z": "z",
    }
)

# materialize and clean index
pts = pts.compute()
pts = pts.reset_index(drop=True)
pts.index = pd.RangeIndex(len(pts))

# make sure there are no duplicate columns
pts = pts.loc[:, ~pts.columns.duplicated()]
pts["gene"] = pts["gene"].astype("category")
sdata.points["transcripts"] = sd.models.PointsModel.parse(pts)

# also reading in the multi-z layers
polygons_layers_gz_path = snakemake.input.polygons
shapes_dict = {}

polygons_layers_gdf = read_geojson_gz(polygons_layers_gz_path)
for z, gdf in polygons_layers_gdf.groupby("layer", sort=True):
    sdata.shapes[f"cell_boundaries_z{int(z)}"] = sd.models.ShapesModel.parse(
        gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    )
    sdata.shapes[f"cell_boundaries_z{int(z)}"].set_index(
        "cell", drop=True, inplace=True
    )

sdata.shapes["cell_boundaries"].set_index(
    "cell", drop=True, inplace=True
)

# adding the images
img = sdata_xenium.images["morphology_focus"]
sdata.images["morphology_focus"] = img
sdata.shapes["nucleus_boundaries"] = sdata_xenium.shapes["nucleus_boundaries"]
sdata.shapes["nucleus_boundaries"].index.name = "cell"

xenium_transformation = get_transformation(sdata_xenium.shapes["cell_boundaries"])
set_transformation(sdata.shapes["cell_boundaries"], xenium_transformation)

for k, shape_layer in sdata.shapes.items():
    if k.startswith("cell_boundaries_z"):
        set_transformation(shape_layer, xenium_transformation)

set_transformation(sdata.points["transcripts"], xenium_transformation)

# read into segtraq
st = segtraq.SegTraQ(
    sdata,
    points_cell_id_key="assignment",
    points_background_id=None,
    points_gene_key="gene",
    tables_area_key=None,
    tables_cell_id_key="cell",
    shapes_cell_id_key="cell",
    nucleus_shapes_cell_id_key="cell",
    tables_centroid_x_key="centroid_x",
    tables_centroid_y_key="centroid_y",
)

# Load scRNA-seq data
adata_ref = ad.read_h5ad(snakemake.input.adata)
shapes_key_list = ["cell_boundaries_z0", "cell_boundaries_z1", "cell_boundaries_z2", "cell_boundaries_z3"]

# run segtraq metrics (just bl for now, can extend later)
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
    heterotypic_overlap_kwargs={"shapes_key_list": shapes_key_list},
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
