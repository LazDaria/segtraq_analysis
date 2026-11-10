from abc_atlas_access.abc_atlas_cache.abc_project_cache import AbcProjectCache
import anndata as ad
from pathlib import Path

out_path = Path(snakemake.output.h5ad_file)
ref_path = Path(snakemake.params.ref_path)
cells_per_subclass = int(snakemake.params.cells_per_subclass)

ref_path.mkdir(parents=True, exist_ok=True)

cache = AbcProjectCache.from_cache_dir(ref_path)

DATA_DIR = "WMB-10Xv3"
RANDOM_STATE = 42

cell_meta = cache.get_metadata_dataframe(
    directory="WMB-10X",
    file_name="cell_metadata",
    dtype={"cell_label": str},
).set_index("cell_label")

cluster_meta = cache.get_metadata_dataframe(
    directory="WMB-taxonomy",
    file_name="cluster_to_cluster_annotation_membership_pivoted",
)

cell_meta["cluster_alias"] = cell_meta["cluster_alias"].astype(str)
cluster_meta["cluster_alias"] = cluster_meta["cluster_alias"].astype(str)

cell_meta = cell_meta.join(
    cluster_meta.set_index("cluster_alias"),
    on="cluster_alias",
    rsuffix="_tax",
)

files = [
    f for f in cache.list_expression_matrix_files(DATA_DIR)
    if f.endswith("/raw")
]

partial = []

for f in files:
    print("Processing", f)
    path = cache.get_data_path(DATA_DIR, f)

    a = ad.read_h5ad(path)
    a.obs_names = a.obs_names.astype(str)

    cols = [c for c in cell_meta.columns if c not in a.obs.columns]
    a.obs = a.obs.join(cell_meta[cols])
    a = a[a.obs["subclass"].notna()].copy()

    # pre-sample to reduce memory
    idx = (
        a.obs
        .groupby("subclass", observed=True, group_keys=False)
        .apply(lambda x: x.sample(
            min(len(x), cells_per_subclass),
            random_state=RANDOM_STATE,
        ))
        .index
    )

    partial.append(a[idx].copy())

ref = ad.concat(partial, join="inner", label="source_file", keys=files)

# final global cap, because some SUBCLASSes may occur in several files
idx = (
    ref.obs
    .groupby("subclass", observed=True, group_keys=False)
    .apply(lambda x: x.sample(
        min(len(x), cells_per_subclass),
        random_state=RANDOM_STATE,
    ))
    .index
)

ref = ref[idx].copy()
ref.write_h5ad(out_path)