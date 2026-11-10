"""Prepare Proseg 3 SpatialData with Xenium morphology, nuclei and raw coordinates."""
import gzip
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import spatialdata as sd
from spatialdata.models import PointsModel, ShapesModel, TableModel
from spatialdata.transformations import get_transformation, set_transformation


def main(snakemake):
    sdata = sd.read_zarr(snakemake.input.zarr)
    xenium = sd.read_zarr(snakemake.input.xenium_zarr)
    transformations = get_transformation(xenium.shapes["cell_boundaries"], get_all=True)

    # Proseg's x/y/z are repositioned; observed_x/y are the measured positions.
    transcripts = sdata.points["transcripts"].rename(columns={
        "x": "repositioned_x", "y": "repositioned_y", "z": "repositioned_z",
        "observed_x": "x", "observed_y": "y", "observed_z": "z",
    }).compute().reset_index(drop=True)

    # observed_z is clipped by Proseg. Recover raw Xenium z by transcript identity,
    # rather than row order, including transcripts assigned to background.
    xenium_tx = xenium.points["transcripts"][["transcript_id", "x", "y", "z", "feature_name", "qv"]].compute()
    if xenium_tx["transcript_id"].duplicated().any():
        raise ValueError("Xenium transcript_id values must be unique to restore raw z coordinates")
    original_z = xenium_tx.set_index("transcript_id")["z"]
    transcripts["z"] = transcripts["transcript_id"].map(original_z)
    missing = transcripts["z"].isna()
    if missing.any():
        raise ValueError(
            f"Could not restore raw Xenium z for {int(missing.sum())} Proseg transcripts"
        )
    # Proseg's 60 µm proximity filter removes transcripts far from initial cell centroids.
    # TODO - raise issue in Segger github repo to keep raw transcripts and only add assigned ID
    missing_tx = xenium_tx.loc[~xenium_tx["transcript_id"].isin(transcripts["transcript_id"])].rename(
        columns={"feature_name": "gene"},
    ).copy()
    missing_tx["assignment"] = float("nan")
    missing_tx["background"] = True
    transcripts = pd.concat([transcripts, missing_tx], ignore_index=True)
    transcripts["gene"] = transcripts["gene"].astype("category")
    sdata.points["transcripts"] = PointsModel.parse(
        transcripts,
        coordinates={"x": "x", "y": "y", "z": "z"},
        feature_key="gene", instance_key="assignment",
        transformations=transformations,
    )

    def cell_shapes(gdf):
        if "cell" in gdf.columns:
            gdf = gdf.set_index("cell", drop=True)
        elif gdf.index.name != "cell":
            raise ValueError("Proseg cell boundaries must identify cells with 'cell'")
        gdf = gdf.loc[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
        result = ShapesModel.parse(gdf)
        set_transformation(result, transformations, set_all=True)
        return result

    sdata.shapes["cell_boundaries"] = cell_shapes(sdata.shapes["cell_boundaries"])
    with gzip.open(snakemake.input.polygons, "rt") as handle:
        polygons = gpd.GeoDataFrame.from_features(json.load(handle)["features"])
    for layer, gdf in polygons.groupby("layer", sort=True):
        sdata.shapes[f"cell_boundaries_z{int(layer)}"] = cell_shapes(gdf)

    # Xenium elements keep their transformations. Proseg shapes and points use
    # the same micron-to-image coordinate mapping above.
    sdata.images["morphology_focus"] = xenium.images["morphology_focus"]
    sdata.shapes["nucleus_boundaries"] = xenium.shapes["nucleus_boundaries"]

    table = sdata.tables["table"]
    table.obs["region"] = pd.Categorical(["cell_boundaries"] * table.n_obs)
    sdata.tables["table"] = TableModel.parse(
        table, region="cell_boundaries", region_key="region", instance_key="cell",
        overwrite_metadata=True,
    )

    Path(snakemake.output.zarr).parent.mkdir(parents=True, exist_ok=True)
    sdata.write(snakemake.output.zarr)


if __name__ == "__main__":
    main(snakemake)
