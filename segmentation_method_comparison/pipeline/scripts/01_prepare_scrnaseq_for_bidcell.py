import anndata as ad
from typing import List
import pandas as pd
import numpy as np
import scipy.sparse as sp
from pathlib import Path

adata = ad.read_h5ad(snakemake.input.adata)
tx_path = Path(snakemake.input.transcript_path)

def match_with_xenium(
        scRNAseq_adata: ad.AnnData,
        tx_path: Path,
        cell_type_column: str,
        prefixes: tuple[str, ...] = (
            "NegControlProbe_",
            "antisense_",
            "NegControlCodeword_",
            "BLANK_",
            "Blank-",
            "NegPrb",
            "DeprecatedCodeword_",
            "Intergenic_Region_",
            "UnassignedCodeword_",
            "Human_"
        ),
        qv_th: int = 20
) -> List[ad.AnnData]:
    
    """
    BIDCell requires genes to match between scRNA-seq reference files and Xenium transcripts file.
    This function creates reduces the scRNA-seq AnnData object to the common genes between Xenium and the scRNA-seq file and adds 
    genes missing in scRNA-seq as zero counts to the AnnData object.

    Parameters
    ----------
    scRNAseq_adata: ad.AnnData
        AnnData object containing scRNAseq data.
    tx_path: Path
        Path to transcripts file (gzipped csv).
    cell_type_column: str
        Cell type column in anndata.obs.
    prefixes: tuple[str, ...]
        Prefixes of genes that are later excluded from the transcripts in methods like BIDCell or Segger.
    qv_th: int
        Threshold for quality control metric later used to exclude genes from transcripts in methods like BIDCell or Segger.

    Returns
    -------
    ad.AnnData:
        AnnData object containing common and missing genes.
    """
    compression = "gzip" if tx_path.suffixes[-1] == ".gz" else None
    transcripts_df = pd.read_csv(tx_path, compression=compression)

    # Decode bytes to str if needed
    fn = transcripts_df["feature_name"]
    if fn.dtype == object and fn.map(type).eq(bytes).any():
        transcripts_df["feature_name"] = fn.map(lambda x: x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else x)

    genes = transcripts_df.loc[(~transcripts_df["feature_name"].str.startswith(prefixes) & (transcripts_df["qv"] >= qv_th)), "feature_name"].unique().tolist()

    common_genes = list(set(genes) & set(scRNAseq_adata.var.index))
    missing_genes = list(set(genes) - set(scRNAseq_adata.var.index))
    print(f"Number of missing genes: {len(missing_genes)}")
    print(f"Number of common genes: {len(common_genes)}")

    scRNAseq_adata.obs['cell_type'] = scRNAseq_adata.obs[cell_type_column].astype(str)

    adata_com = scRNAseq_adata[:, scRNAseq_adata.var.index.isin(common_genes)]

    # Add genes present only in xenium data as zero matrix to anndata object
    zero_matrix = sp.csr_matrix((scRNAseq_adata.n_obs, len(missing_genes)))
    missing_genes_adata = ad.AnnData(
        X=zero_matrix,
        obs=scRNAseq_adata.obs.copy(),
        var=pd.DataFrame(index=missing_genes)
    )

    adata_all = ad.concat([adata_com, missing_genes_adata], axis=1, merge="same")

    return adata_com, adata_all

def compute_mean_expression(
    adata: ad.AnnData,
    cell_type_column: str,
    batch_column: str = None
) -> pd.DataFrame:
    
    """
    Compute mean expression per cell type for use in methods such as BIDCell and Segger.
    
    Parameters
    ----------
    adata: ad.AnnData
        AnnData object containing scRNA-seq data.
    cell_type_column: str
        Cell type column in anndata.obs.
    batch_column: str
        Column in anndata.obs marking batches by which the mean expression should be separately computed. If data is integrated,
        use a column that is the same for all obs. 

    Returns
    -------
    pd.DataFrame:
        DataFrame of mean expression per cell type.
    """
    if batch_column is None:
        bt_column = "batch"
        adata.obs[bt_column] = ["batch0" for _ in range(adata.shape[0])]
    else:
        bt_column = batch_column


    mean_expression = (
        adata.to_df()
        .groupby([adata.obs[cell_type_column], adata.obs[bt_column]], observed=False)
        .mean()
    )

    # Add cell_type and atlas as columns from the index
    mean_expression["cell_type"] = mean_expression.index.get_level_values(0)
    mean_expression["atlas"] = mean_expression.index.get_level_values(1) #batch annotation has to be called "atlas in BIDCell"

    # Add ct_idx by mapping from obs
    unique_cell_types = sorted(mean_expression["cell_type"].unique())
    ct_idx_mapping = {cell_type: idx for idx, cell_type in enumerate(unique_cell_types)}
    mean_expression["ct_idx"] = mean_expression["cell_type"].map(ct_idx_mapping)

    # Rearrange columns: expression matrix first, then ct_idx, cell_type, and atlas
    expression_columns = mean_expression.columns.difference(["ct_idx", "cell_type", "atlas"]).tolist()
    ordered_columns = expression_columns + ["ct_idx", "cell_type", "atlas"]
    mean_expression = mean_expression[ordered_columns]

    # Reset the index to create a new numeric index
    mean_expression.reset_index(drop=True, inplace=True)

    return mean_expression

def find_markers_bidcell(
    mean_expr_celltype_df: pd.DataFrame,
    lower_perc: int,
    upper_perc: int,
    max_ovrlp_pos: int = 4,
    max_ovrlp_neg: int = 17
) -> List[pd.DataFrame]:

    """
    Find positive and negative markers by identifying the upper and lower x percentile per celltype. Function was copied from BIDCell.

    Parameters
    ----------
    mean_expr_celltype_df: pd.DataFrame
        Dataframe with mean expression per celltype from reference scRNA-seq data.
        The last three columns in the dataframe should be "ct_idx", "cell_type", "atlas".
    lower_perc: int
        Lower percentile threshold for identifying negative markers per cell type. 
    upper_perc: int
        Upper percentile threshold for identifying positive markers per cell type.
    max_ovrlp_pos: int
        Maximum number of celltypes for which a marker is considered positive.
    max_ovrlp_neg: int
        Maximum number of celltypes for which a marker is considered negative.

    Returns
    -------
    List[pd.DataFrame]
        List of dataframe containing positive and negative markers per celltype.
    """

    n_genes = mean_expr_celltype_df.shape[1] - 3

    ct_idx_to_cell_type = mean_expr_celltype_df.groupby("ct_idx", observed=False)["cell_type"].first().to_dict()
    cell_types = list(ct_idx_to_cell_type.values())
    n_cell_types = len(cell_types)

    ref_expr = mean_expr_celltype_df.iloc[:, :n_genes].to_numpy()
    gene_names = mean_expr_celltype_df.columns[:n_genes]

    # Find genes with expressions in bottom x% percentile for every ref cell type
    pct_lower = np.percentile(ref_expr, lower_perc, axis=1, keepdims=True)
    pct_lower = np.tile(pct_lower, (1, n_genes))
    low_expr_true = np.zeros(pct_lower.shape)
    low_expr_true[ref_expr <= pct_lower] = 1

    # Find overlap for different ref samples of the same cell type
    ct_idx = mean_expr_celltype_df["ct_idx"].to_numpy()
    low_expr_true_agg = np.zeros((n_cell_types, n_genes))
    for ct in range(n_cell_types):
        rows = np.where(ct_idx == ct)[0]
        low_expr_true_ct = low_expr_true[rows]
        low_expr_true_agg[ct, :] = np.prod(low_expr_true_ct, axis=0)

    # Set overlaps to 0
    max_overlaps_pos = max_ovrlp_pos
    max_overlaps_neg = max_ovrlp_neg
    overlaps = np.sum(low_expr_true_agg, 0)
    too_many = np.where(overlaps > max_overlaps_neg)[0]
    low_expr_true_agg[:, too_many] = 0

    df_neg = pd.DataFrame(low_expr_true_agg, index=cell_types, columns=gene_names)

    # Find genes with expressions in top x% percentile for every ref cell type
    pct_upper = np.percentile(ref_expr, upper_perc, axis=1, keepdims=True)
    pct_upper = np.tile(pct_upper, (1, n_genes))
    high_expr_true = np.zeros(pct_upper.shape)
    high_expr_true[ref_expr >= pct_upper] = 1

    # Find overlap for different ref samples of the same cell type
    ct_idx = mean_expr_celltype_df["ct_idx"].to_numpy()
    high_expr_true_agg = np.zeros((n_cell_types, n_genes))
    for ct in range(n_cell_types):
        rows = np.where(ct_idx == ct)[0]
        high_expr_true_ct = high_expr_true[rows]
        high_expr_true_agg[ct, :] = np.prod(high_expr_true_ct, axis=0)

    # Set overlaps to 0
    overlaps = np.sum(high_expr_true_agg, 0)
    too_many = np.where(overlaps > max_overlaps_pos)[0]
    high_expr_true_agg[:, too_many] = 0

    df_pos = pd.DataFrame(high_expr_true_agg, index=cell_types, columns=gene_names)

    return df_pos, df_neg

# adding zero counts for genes not present in scRNAseq data
adata_common_genes, adata_all_genes = match_with_xenium(adata, tx_path=tx_path, cell_type_column="celltype_major")
adata = adata_all_genes

# computing mean expression, positive and negative markers
mean_expression = compute_mean_expression(adata=adata, cell_type_column='celltype_major')
df_pos, df_neg = find_markers_bidcell(mean_expression, lower_perc=0.1, upper_perc=0.9)

mean_expression.to_csv(snakemake.output.mean_expression)
df_pos.to_csv(snakemake.output.pos_markers)
df_neg.to_csv(snakemake.output.neg_markers)
