from pathlib import Path

import pandas as pd
import scanpy as sc

adata = sc.read_10x_h5(snakemake.input.counts)
adata.var_names_make_unique()

cd = pd.read_excel(
    snakemake.input.annotations,
    sheet_name="scFFPE-Seq",
    index_col="Barcode",
)

lab = cd["Annotation"].astype("string")
lab[lab.str.contains("Hyb", na=False)] = pd.NA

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

adata.obs = adata.obs.join(cd, how="left")
adata = adata[adata.obs["celltype_major"].notna()].copy()
Path(snakemake.output.h5ad).parent.mkdir(parents=True, exist_ok=True)
adata.write_h5ad(snakemake.output.h5ad)
