
import tifffile
import numpy as np
import glob
from tqdm import tqdm
import copy
from multiprocessing import Pool, cpu_count, Process
import os
import pandas as pd


def process_centroids(chunk, fp_centroids, nuclei_whole, cell_ids_all, hs, ws):
    df_chunk = pd.DataFrame(0.0, index=cell_ids_all, columns=["x", "y"])
    # print(df_chunk.dtypes)

    for c_id in chunk:
        mass_x, mass_y = np.where(nuclei_whole == c_id)
        cent_h = np.average(mass_x) + float(hs)
        cent_w = np.average(mass_y) + float(ws)
        df_chunk.loc[c_id, "x"] = cent_w
        df_chunk.loc[c_id, "y"] = cent_h
        # print(c_id, cent_h, df_chunk.loc[c_id, "x"], cent_w)

    fp_out = fp_centroids.replace("CHUNK", str(chunk[0]))
    df_chunk.to_csv(fp_out)


if True:

    # CHANGE THESE 3 FOR YOUR COMPUTER/FILES
    # fps_nuclei = ["_breast2/nuclei.tif"]
    # n_cpus = 8
    # dir_out = "_breast2/nuclei"
    directory = str(snakemake.params.data_dir)
    pattern = "cell_gene_matrices/*/expr_mat.csv"
    for fp_expr_mat in glob.glob(f"{directory}/{pattern}"):
        date = os.path.basename(os.path.dirname(fp_expr_mat))
        base_dir = f"{directory}/model_outputs/{date}/test_output"

        fps_nuclei = glob.glob(base_dir + "/**/*_connected.tif", recursive=True)
        n_cpus = int(snakemake.threads)
        dir_out = os.path.join(os.path.dirname(fp_expr_mat), "cell_centroids")

        #########

        if len(fps_nuclei) == 0:
            print("no segmentation tif found for", fp_expr_mat)
            continue

        if not os.path.exists(dir_out):
            os.makedirs(dir_out)

        print(len(fps_nuclei), "segmentation tif found")

        fp_centroids = f"{dir_out}/centroids_chunk_CHUNK.csv"

        for fp_nuclei in tqdm(fps_nuclei):
            # dir_out = fp_nuclei.replace("_processed.tif", "")

            fp_centroids_all = f"{dir_out}/{os.path.basename(fp_nuclei).replace('.tif', '_centroids.csv')}"

            nuclei_whole = tifffile.imread(fp_nuclei)

            hs = 0
            ws = 0
            hsize = nuclei_whole.shape[0]
            wsize = nuclei_whole.shape[1]

            print(len(np.unique(nuclei_whole)), "nuclei")
            print(nuclei_whole.shape, "shape")
            # exit()

            # CENTROIDS
            cell_ids_all = np.unique(nuclei_whole)
            cell_ids_all = cell_ids_all[cell_ids_all != 0]

            # exit()

            all_splits = [chunk for chunk in np.array_split(cell_ids_all, n_cpus) if len(chunk) > 0]
            processes = []

            for chunk in all_splits:
                p = Process(
                    target=process_centroids, args=(chunk, fp_centroids, nuclei_whole, cell_ids_all, hs, ws)
                )
                processes.append(p)
                p.start()

            for p in processes:
                p.join()

            print("combining centroids chunks")
            df_cent = pd.DataFrame(0.0, index=cell_ids_all, columns=["x", "y"])
            fp_chunks = glob.glob(dir_out + "/centroids_chunk_*.csv")
            for fpc in fp_chunks:
                df_i = pd.read_csv(fpc, index_col=0)
                df_cent = df_cent.add(df_i)
                os.remove(fpc)
            print("obtained centroids")
            print(df_cent["x"].min(), df_cent["x"].max())
            print(df_cent["y"].min(), df_cent["y"].max())
            df_cent.to_csv(fp_centroids_all)

            df_expr = pd.read_csv(fp_expr_mat, index_col=0)
            df_expr = df_expr.drop(columns=["x", "y"], errors="ignore")
            df_expr = df_expr.merge(
                df_cent,
                left_on="cell_id",
                right_index=True,
                how="left",
            )
            df_expr.to_csv(fp_expr_mat)
