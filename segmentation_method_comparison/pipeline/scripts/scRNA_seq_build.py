import subprocess

import pandas as pd
import scanpy as sc

# Following workflow from 
# LMWeber Script on loading Chromium data:
# https://github.com/lmweber/STexampleData/blob/devel/inst/scripts/make-data-Janesick-breastCancer-Chromium.R
# OSTA Guide on processing the Chromium data:
# https://lmweber.org/OSTA/pages/seq-deconvolution.html#:~:text=e.%C2%A0Annogrp\).\-,Code\,-%23%20retrieve%20dataset%20from


# Download data
subprocess.run(
    [
        "wget", "-O", "count_matrix.h5",
        "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSM7782698&format=file&file=GSM7782698%5Fcount%5Fraw%5Ffeature%5Fbc%5Fmatrix%2Eh5",
    ],
    check=True,
)

subprocess.run(
    [
        "wget", "-O", "Cell_Barcode_Type_Matrices.xlsx",
        "https://zenodo.org/records/10076046/files/Cell_Barcode_Type_Matrices.xlsx?download=1",
    ],
    check=True,
)


# Read counts and use unique gene symbols
adata = sc.read_10x_h5("count_matrix.h5")
adata.var_names_make_unique()


# Read annotations
cd = pd.read_excel(
    "Cell_Barcode_Type_Matrices.xlsx",
    sheet_name="scFFPE-Seq",
    index_col="Barcode",
)

lab = cd["Annotation"].astype("string")

# Remove hybrid mixtures
lab[lab.str.contains("Hyb", na=False)] = pd.NA

# Simplify annotations
patterns = {
    "B Cell": "B",
    "T Cell": "T",
    "Mac": "macro",
    "Mast": "mast",
    "DCs": "dendritic",
    "Peri": "perivas",
    "End": "endo",
    "Str": "stromal",
    "Inv": "tumor",
    "Myo": "myoepi",
}

for pattern, replacement in patterns.items():
    lab[lab.str.contains(pattern, na=False)] = replacement

lab = lab.str.replace(r"\s", "", regex=True)
cd["celltype_major"] = lab


# Add annotation metadata by barcode
adata.obs = adata.obs.join(cd, how="left")

# Keep annotated, non-hybrid cells
adata = adata[adata.obs["celltype_major"].notna()].copy()

adata.write_h5ad("Janesick_breastCancer_Chromium.h5ad")