# CosMx IO code adapted from spatialdata_io
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import dask.array as da
import numpy as np
import pandas as pd
import pyarrow as pa
from anndata import AnnData
from dask_image.imread import imread
import geopandas as gpd
from scipy.sparse import csr_matrix
from skimage.transform import estimate_transform
from spatialdata import SpatialData
from spatialdata._logging import logger
from spatialdata.models import Image2DModel, Labels2DModel, PointsModel, TableModel, ShapesModel
from spatialdata.transformations.transformations import Affine, Identity

from spatialdata_io._constants._constants import CosmxKeys
from spatialdata_io._docs import inject_docs

from shapely.geometry import MultiPoint

import spatialdata as sd

def create_spatialdata_for_single_roi(sdata, roi):
    points = sdata.points[f'{roi}_points']
    shapes = sdata.shapes[f'{roi}_shapes']
    adata = sdata.tables['table']
    adata = adata[adata.obs['fov'] == roi].copy()
    adata.uns['spatialdata_attrs'] = {'region': 'cell_boundaries', 'region_key': 'region', 'instance_key': 'cell_ID'}
    adata.obs['region'] = 'cell_boundaries'
    adata.obs['region'] = adata.obs['region'].astype("category")
    
    # --- keep only global transformation ---
    points.attrs["transform"] = {'global': sdata.points[f'{roi}_points'].attrs["transform"]['global']}
    shapes.attrs["transform"] = {'global': sdata.shapes[f'{roi}_shapes'].attrs["transform"]['global']}
    
    sdata = SpatialData(shapes={"cell_boundaries": shapes}, points={"transcripts": points}, tables={"table": adata})
    return sdata

def build_polygon(group):
    points = list(zip(group["x_local_px"], group["y_local_px"]))
    if len(points) >= 3:
        return MultiPoint(points).convex_hull
    return None

def _set_reader_metadata(sdata: SpatialData, reader: str) -> SpatialData:
    """Set spatialdata-io provenance metadata on a SpatialData object."""
    from spatialdata_io import __version__

    sdata.attrs["spatialdata_io_software_version"] = __version__
    sdata.attrs["spatialdata_io_reader"] = reader
    return sdata

def cosmx(
    path: str | Path,
    dataset_id: str | None = None,
    transcripts: bool = True,
    imread_kwarg = {},
    image_models_kwargs = {},
) -> SpatialData:
    """Read *Cosmx Nanostring* data.

    This function reads the following files:

        - ``<dataset_id>_`{cx.COUNTS_SUFFIX!r}```: Counts matrix.
        - ``<dataset_id>_`{cx.METADATA_SUFFIX!r}```: Metadata file.
        - ``<dataset_id>_`{cx.FOV_SUFFIX!r}```: Field of view file.


    Parameters
    ----------
    path
        Path to the root directory containing *Nanostring* files.
    dataset_id
        Name of the dataset.
    transcripts
        Whether to also read in transcripts information.
    imread_kwargs
        Keyword arguments passed to :func:`dask_image.imread.imread`.
    image_models_kwargs
        Keyword arguments passed to :class:`spatialdata.models.Image2DModel`.

    Returns
    -------
    :class:`spatialdata.SpatialData`
    """
    path = Path(path)

    # tries to infer dataset_id from the name of the counts file
    if dataset_id is None:
        counts_files = [f for f in os.listdir(path) if str(f).endswith(CosmxKeys.COUNTS_SUFFIX)]
        if len(counts_files) == 1:
            found = re.match(rf"(.*)_{CosmxKeys.COUNTS_SUFFIX}", counts_files[0])
            if found:
                dataset_id = found.group(1)
    if dataset_id is None:
        raise ValueError("Could not infer `dataset_id` from the name of the counts file. Please specify it manually.")

    # check for file existence
    counts_file = path / f"{dataset_id}_{CosmxKeys.COUNTS_SUFFIX}"
    if not counts_file.exists():
        raise FileNotFoundError(f"Counts file not found: {counts_file}.")
    if transcripts:
        transcripts_file = path / f"{dataset_id}_{CosmxKeys.TRANSCRIPTS_SUFFIX}"
        if not transcripts_file.exists():
            raise FileNotFoundError(f"Transcripts file not found: {transcripts_file}.")
    else:
        transcripts_file = None
    meta_file = path / f"{dataset_id}_{CosmxKeys.METADATA_SUFFIX}"
    if not meta_file.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_file}.")
    fov_file = path / f"{dataset_id}_{CosmxKeys.FOV_SUFFIX}"
    if not fov_file.exists():
        raise FileNotFoundError(f"Found field of view file: {fov_file}.")

    counts = pd.read_csv(counts_file, header=0, index_col=CosmxKeys.INSTANCE_KEY)
    counts.index = (
        counts.index.astype(str)
        .str.cat(counts.pop(CosmxKeys.FOV).astype(str).values, sep="_")
        .astype(object)
    )

    obs = pd.read_csv(meta_file, header=0, index_col=CosmxKeys.INSTANCE_KEY)
    obs[CosmxKeys.FOV] = pd.Categorical(obs[CosmxKeys.FOV].astype(str))
    obs[CosmxKeys.REGION_KEY] = pd.Categorical(obs[CosmxKeys.FOV].astype(str).apply(lambda s: s + "_shapes"))
    obs[CosmxKeys.INSTANCE_KEY] = obs.index.astype(np.int64)
    obs.rename_axis(None, inplace=True)
    obs.index = (
    obs.index.astype(str)
        .str.cat(obs[CosmxKeys.FOV].values, sep="_")
        .astype(object)
    )

    common_index = obs.index.intersection(counts.index)

    adata = AnnData(
        csr_matrix(counts.loc[common_index, :].values),
        #dtype=counts.values.dtype,
        obs=obs.loc[common_index, :],
    )
    adata.var_names = counts.columns

    table = TableModel.parse(
        adata,
        region=list(set(adata.obs[CosmxKeys.REGION_KEY].astype(str).tolist())),
        region_key=CosmxKeys.REGION_KEY.value,
        instance_key=CosmxKeys.INSTANCE_KEY.value,
    )

    fovs_counts = list(map(str, adata.obs.fov.astype(int).unique()))

    affine_transforms_to_global = {}

    for fov in fovs_counts:
        idx = table.obs.fov.astype(str) == fov
        loc = table[idx, :].obs[[CosmxKeys.X_LOCAL_CELL, CosmxKeys.Y_LOCAL_CELL]].values
        glob = table[idx, :].obs[[CosmxKeys.X_GLOBAL_CELL, CosmxKeys.Y_GLOBAL_CELL]].values
        out = estimate_transform(ttype="affine", src=loc, dst=glob)
        affine_transforms_to_global[fov] = Affine(
            # out.params, input_coordinate_system=input_cs, output_coordinate_system=output_cs
            out.params,
            input_axes=("x", "y"),
            output_axes=("x", "y"),
        )

    table.obsm["global"] = table.obs[[CosmxKeys.X_GLOBAL_CELL, CosmxKeys.Y_GLOBAL_CELL]].to_numpy()
    table.obsm["spatial"] = table.obs[[CosmxKeys.X_LOCAL_CELL, CosmxKeys.Y_LOCAL_CELL]].to_numpy()
    table.obs.drop(
        columns=[CosmxKeys.X_LOCAL_CELL, CosmxKeys.Y_LOCAL_CELL, CosmxKeys.X_GLOBAL_CELL, CosmxKeys.Y_GLOBAL_CELL],
        inplace=True,
    )

    # prepare to read images and labels
    file_extensions = (".jpg", ".png", ".jpeg", ".tif", ".tiff")
    pat = re.compile(r".*_F(\d+)")

    points: dict[str, DaskDataFrame] = {}
    if transcripts:
        import tempfile
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmpdir:
            assert transcripts_file is not None
            transcripts_data = pd.read_csv(transcripts_file, header=0)
            transcripts_data.to_parquet(Path(tmpdir) / "transcripts.parquet")

            ptable = pq.read_table(Path(tmpdir) / "transcripts.parquet")
            for fov in fovs_counts:
                aff = affine_transforms_to_global[fov]
                sub_table = ptable.filter(pa.compute.equal(ptable.column(CosmxKeys.FOV), int(fov))).to_pandas()
                sub_table[CosmxKeys.INSTANCE_KEY] =sub_table[CosmxKeys.INSTANCE_KEY].astype(np.int64)
                # we rename z because we want to treat the data as 2d
                sub_table.rename(columns={"z": "z_raw"}, inplace=True)
                if len(sub_table) > 0:
                    points[f"{fov}_points"] = PointsModel.parse(
                        sub_table,
                        coordinates={"x": CosmxKeys.X_LOCAL_TRANSCRIPT, "y": CosmxKeys.Y_LOCAL_TRANSCRIPT},
                        feature_key=CosmxKeys.TARGET_OF_TRANSCRIPT,
                        instance_key=CosmxKeys.INSTANCE_KEY,
                        transformations={
                            fov: Identity(),
                            "global": aff,
                        },
                    )
                    
    # read polygons as shapes
    shapes: dict[str, DaskDataFrame] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        assert transcripts_file is not None
        gdf = gpd.read_file(path / f"{dataset_id}_polygons.csv")
        gdf.to_parquet(Path(tmpdir) / "polygons.parquet")
        ptable = pq.read_table(Path(tmpdir) / "polygons.parquet")
        for fov in fovs_counts:
            aff = affine_transforms_to_global[fov]
            sub_table = ptable.filter(pa.compute.equal(ptable.column(CosmxKeys.FOV), str(fov))).to_pandas()
            sub_table["cellID"] = sub_table["cellID"].astype("category")
            
            # converting the format into a valid geopandas df
            poly_series = (
                sub_table.groupby(["fov", "cellID"], observed=True)
                  .apply(build_polygon, include_groups=False)
                  .dropna()
            )

            gdf = gpd.GeoDataFrame(
                poly_series.reset_index(name="geometry"),
                geometry="geometry"
            )
            gdf["cellID"] = gdf["cellID"].astype(int)
            
            if len(sub_table) > 0:
                shapes[f"{fov}_shapes"] = ShapesModel.parse(
                    gdf,
                    transformations={
                        fov: Identity(),
                        "global": aff,
                    },
                )

    sdata = SpatialData(shapes=shapes, points=points, tables={"table": table})
    return _set_reader_metadata(sdata, "cosmx")

cosmx_path = snakemake.params.cosmx_path
dataset_id = snakemake.params.dataset_id
zarr_dir = snakemake.output.zarr_dir
fov_list_file = snakemake.output.fov_list

# === READING THE SPATIALDATA OBJECT ===
sdata = cosmx(cosmx_path, dataset_id=dataset_id)
# writing the full spatialdata object to zarr
sdata.write(zarr_dir + f'/{dataset_id}.zarr')

# === PUTTING EACH FOV INTO ITS OWN SDATA OBJECT ===
fovs = [x.replace("_points", "") for x in sdata.points.keys()]
for fov in fovs:
    sdata_subset = create_spatialdata_for_single_roi(sdata, roi=fov)
    sdata_subset.write(zarr_dir + f'/{dataset_id}_{fov}.zarr')

# === WRITE FOV LIST FILE ===
with open(fov_list_file, "w") as f:
    for fov in fovs:
        f.write(fov + "\n")
