# CosMx IO code adapted from spatialdata_io
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute  # noqa: F401  (makes pa.compute available)
import pyarrow.parquet as pq
import geopandas as gpd
from anndata import AnnData
from scipy.sparse import csr_matrix
from shapely.geometry import MultiPoint
from skimage.transform import estimate_transform
from spatialdata import SpatialData
from spatialdata.models import PointsModel, TableModel, ShapesModel
from spatialdata.transformations import get_transformation
from spatialdata.transformations.transformations import Affine, Identity

from spatialdata_io._constants._constants import CosmxKeys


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


def apply_affine_to_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homogeneous affine matrix to an (N, 2) array of x/y points."""
    homogeneous = np.hstack([points, np.ones((points.shape[0], 1))])
    return (homogeneous @ matrix.T)[:, :2]


def compute_fov_bounds(sdata: SpatialData) -> pd.DataFrame:
    """Bounding box of each FOV's cell shapes, in local and global coordinates."""
    records = []
    for key, gdf in sdata.shapes.items():
        fov = key.replace("_shapes", "")

        # bounding box in local coordinates
        minx, miny, maxx, maxy = gdf.total_bounds

        # 4 corners of the bounding box
        corners = np.array([
            [minx, miny],
            [maxx, miny],
            [maxx, maxy],
            [minx, maxy],
        ])

        # local -> global affine as a 3x3 matrix
        transform = get_transformation(gdf, to_coordinate_system="global")
        matrix = transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))

        transformed_corners = apply_affine_to_points(corners, matrix)
        minx_t, miny_t = transformed_corners.min(axis=0)
        maxx_t, maxy_t = transformed_corners.max(axis=0)

        records.append({
            "fov": fov,
            "min_x": minx_t,
            "min_y": miny_t,
            "width": maxx_t - minx_t,
            "height": maxy_t - miny_t,
            "local_min_x": minx,
            "local_min_y": miny,
            "local_width": maxx - minx,
            "local_height": maxy - miny,
        })

    df = pd.DataFrame.from_records(records)
    # sort numerically by FOV where possible
    df = df.iloc[pd.to_numeric(df["fov"], errors="coerce").argsort(kind="stable")]
    return df.reset_index(drop=True)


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
    imread_kwarg={},
    image_models_kwargs={},
) -> SpatialData:
    """Read *Cosmx Nanostring* data.

    Parameters
    ----------
    path
        Path to the root directory containing *Nanostring* files.
    dataset_id
        Name of the dataset.
    transcripts
        Whether to also read in transcripts information.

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
        raise FileNotFoundError(f"Field of view file not found: {fov_file}.")
    polygons_file = path / f"{dataset_id}_polygons.csv"
    if not polygons_file.exists():
        raise FileNotFoundError(f"Polygons file not found: {polygons_file}.")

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
<<<<<<< HEAD
        obs.index.astype(str)
=======
    obs.index.astype(str)
>>>>>>> origin/main
        .str.cat(obs[CosmxKeys.FOV].values, sep="_")
        .astype(object)
    )

    common_index = obs.index.intersection(counts.index)

    adata = AnnData(
        csr_matrix(counts.loc[common_index, :].values),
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

    # read transcripts as points
    points = {}
    if transcripts:
        with tempfile.TemporaryDirectory() as tmpdir:
            assert transcripts_file is not None
            transcripts_data = pd.read_csv(transcripts_file, header=0)
            transcripts_data.to_parquet(Path(tmpdir) / "transcripts.parquet")

            ptable = pq.read_table(Path(tmpdir) / "transcripts.parquet")
            for fov in fovs_counts:
                aff = affine_transforms_to_global[fov]
                sub_table = ptable.filter(pa.compute.equal(ptable.column(CosmxKeys.FOV), int(fov))).to_pandas()
                sub_table[CosmxKeys.INSTANCE_KEY] = sub_table[CosmxKeys.INSTANCE_KEY].astype(np.int64)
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
    shapes = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        gdf = gpd.read_file(polygons_file)
        gdf.to_parquet(Path(tmpdir) / "polygons.parquet")
        ptable = pq.read_table(Path(tmpdir) / "polygons.parquet")
        for fov in fovs_counts:
            aff = affine_transforms_to_global[fov]
            sub_table = ptable.filter(pa.compute.equal(ptable.column(CosmxKeys.FOV), str(fov))).to_pandas()
            if len(sub_table) == 0:
                continue
            sub_table["cellID"] = sub_table["cellID"].astype("category")

            # converting the format into a valid geopandas df
            poly_series = (
                sub_table.groupby(["fov", "cellID"], observed=True)
                .apply(build_polygon, include_groups=False)
                .dropna()
            )

            gdf = gpd.GeoDataFrame(
                poly_series.reset_index(name="geometry"),
                geometry="geometry",
            )
            gdf["cellID"] = gdf["cellID"].astype(int)

            shapes[f"{fov}_shapes"] = ShapesModel.parse(
                gdf,
                transformations={
                    fov: Identity(),
                    "global": aff,
                },
            )

    sdata = SpatialData(shapes=shapes, points=points, tables={"table": table})
    return _set_reader_metadata(sdata, "cosmx")

<<<<<<< HEAD

cosmx_path = snakemake.input.cosmx_path
=======
cosmx_path = snakemake.params.cosmx_path
>>>>>>> origin/main
dataset_id = snakemake.params.dataset_id
zarr_dir = snakemake.output.zarr_dir
fov_list_file = snakemake.output.fov_list
fov_bounds_file = snakemake.output.fov_bounds

os.makedirs(zarr_dir, exist_ok=True)

# === READING THE SPATIALDATA OBJECT ===
sdata = cosmx(cosmx_path, dataset_id=dataset_id)

# === COMPUTE AND WRITE FOV BOUNDING BOXES ===
# computed before writing/subsetting, while each shapes element still carries its "global" transform
fov_bounds = compute_fov_bounds(sdata)
fov_bounds.to_csv(fov_bounds_file, index=False)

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
