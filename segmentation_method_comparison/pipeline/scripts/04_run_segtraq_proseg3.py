import spatialdata as sd
import pandas as pd
import segtraq
import geopandas as gpd
import gzip
import json
import anndata as ad
import scanpy as sc
from spatialdata.transformations import Identity, set_transformation


def read_geojson_gz(path):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    return gpd.GeoDataFrame.from_features(data["features"])


# read the proseg output directly (no Xenium bundle needed)
sdata = sd.read_zarr(snakemake.input.zarr)

# renaming transcript coordinates: use the observed (original) positions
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

# multi-z cell polygon layers
polygons_layers_gdf = read_geojson_gz(snakemake.input.polygons)
for z, gdf in polygons_layers_gdf.groupby("layer", sort=True):
    key = f"cell_boundaries_z{int(z)}"
    sdata.shapes[key] = sd.models.ShapesModel.parse(
        gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    )
    sdata.shapes[key].set_index("cell", drop=True, inplace=True)

sdata.shapes["cell_boundaries"].set_index("cell", drop=True, inplace=True)

# Proseg coordinates are already in microns, which is the Xenium "global" space
# (the Xenium reader also uses Identity for shapes/points), so set Identity explicitly
# instead of copying it from the Xenium sdata.
for k, shape_layer in sdata.shapes.items():
    if k == "cell_boundaries" or k.startswith("cell_boundaries_z"):
        set_transformation(shape_layer, Identity(), to_coordinate_system="global")
set_transformation(sdata.points["transcripts"], Identity(), to_coordinate_system="global")

# read into segtraq
# No nucleus boundaries / morphology image without the Xenium bundle,
# so nucleus-based metrics are disabled.
st = segtraq.SegTraQ(
    sdata,
    images_key=None,
    points_cell_id_key='assignment',
    points_gene_key='gene',
    shapes_cell_id_key='cell',
    points_background_id=None,
    tables_cell_id_key='cell',
    tables_area_key=None,
    tables_centroid_x_key='centroid_x',
    tables_centroid_y_key='centroid_y',
    nucleus_shapes_key=None
)

# Load scRNA-seq data
adata_ref = ad.read_h5ad(snakemake.input.adata)
shapes_key_list = [
    "cell_boundaries_z0",
    "cell_boundaries_z1",
    "cell_boundaries_z2",
    "cell_boundaries_z3",
]

# run segtraq metrics
st.run_all(
    adata_ref=adata_ref,
    ref_cell_type="celltype_major",
    ref_raw_counts_layer="raw",
    supervised_kwargs={"run_rctd": True}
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
