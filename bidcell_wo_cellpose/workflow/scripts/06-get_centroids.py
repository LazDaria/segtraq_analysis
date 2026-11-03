import glob
import os

import pandas as pd
import tifffile
from skimage.measure import regionprops_table
from tqdm import tqdm


directory = str(snakemake.params.data_dir)
with open(snakemake.input.timestamp) as handle:
    timestamp = handle.read().strip()
if not timestamp:
    raise RuntimeError("BIDCell timestamp is empty")

fp_expr_mat = f"{directory}/cell_gene_matrices/{timestamp}/expr_mat.csv"
if not os.path.isfile(fp_expr_mat):
    raise FileNotFoundError(fp_expr_mat)

for fp_expr_mat in [fp_expr_mat]:

    date = os.path.basename(os.path.dirname(fp_expr_mat))
    base_dir = f"{directory}/model_outputs/{date}/test_output"

    fps_nuclei = glob.glob(
        base_dir + "/**/*_connected.tif",
        recursive=True,
    )

    dir_out = os.path.join(
        os.path.dirname(fp_expr_mat),
        "cell_centroids",
    )

    if len(fps_nuclei) == 0:
        print("no segmentation tif found for", fp_expr_mat)
        continue

    os.makedirs(dir_out, exist_ok=True)

    print(len(fps_nuclei), "segmentation tif found")

    for fp_nuclei in tqdm(fps_nuclei):

        fp_centroids_all = os.path.join(
            dir_out,
            os.path.basename(fp_nuclei).replace(
                ".tif",
                "_centroids.csv",
            ),
        )

        print("Reading segmentation:", fp_nuclei)
        nuclei_whole = tifffile.imread(fp_nuclei)

        print(nuclei_whole.shape, "shape")

        print("Computing centroids")

        props = regionprops_table(
            nuclei_whole,
            properties=("label", "centroid"),
        )

        df_cent = pd.DataFrame(props).rename(
            columns={
                "label": "cell_id",
                "centroid-0": "y",
                "centroid-1": "x",
            }
        )

        df_cent = df_cent.set_index("cell_id")

        print(len(df_cent), "cells")
        print("x range:", df_cent["x"].min(), df_cent["x"].max())
        print("y range:", df_cent["y"].min(), df_cent["y"].max())

        df_cent.to_csv(fp_centroids_all)

        print("Adding centroids to expression matrix")

        df_expr = pd.read_csv(
            fp_expr_mat,
            index_col=0,
        )

        df_expr = df_expr.drop(
            columns=["x", "y"],
            errors="ignore",
        )

        df_expr = df_expr.merge(
            df_cent,
            left_on="cell_id",
            right_index=True,
            how="left",
        )

        df_expr.to_csv(fp_expr_mat)

        print("Finished:", fp_expr_mat)