import numpy as np
import spatialdata as sd

from spatialdata.models import PointsModel


visium = sd.read_zarr(snakemake.input.visium)
proseg = sd.read_zarr(snakemake.input.proseg)


def remove_genes(sdata, table_key, gene_key, genes):
    adata = sdata.tables[table_key]
    sdata.tables[table_key] = adata[
        :, ~adata.var_names.isin(genes)
    ].copy()

    points = sdata.points["transcripts"]
    transform = points.attrs["transform"]

    points = points[~points[gene_key].isin(genes)]

    sdata.points["transcripts"] = PointsModel.parse(points)
    sdata.points["transcripts"].attrs["transform"] = transform


# ProSeg contains ambiguous duplicated gene symbols that can't be distinguished due to missing Ensemble IDs
var_names = proseg.tables["table"].var_names
duplicated = var_names[var_names.duplicated(keep=False)].unique()

remove_genes(
    visium,
    "cell_segmentations",
    "feature_name",
    duplicated,
)

remove_genes(
    proseg,
    "table",
    "gene",
    duplicated,
)

visium.write(snakemake.output.visium, overwrite=True)
proseg.write(snakemake.output.proseg, overwrite=True)