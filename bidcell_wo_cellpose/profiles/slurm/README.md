# SLURM execution

Run this profile from the standalone segmentation directory with Snakemake 9
and `snakemake-executor-plugin-slurm`. `run_bidcell` requests 32 threads from
the Snakefile, 256 GB RAM and one GPU on `gpu-training`. Adjust partition and
time limits to match your cluster.

The comparison pipeline has its own combined profile. Imported rule names
have a `bidcell_` prefix, so its training resources target
`bidcell_run_bidcell`. A selected `existing_timestamp` uses `reuse_bidcell`
and does not request GPU training.

Large expression maps remain in `paths.work_root`; choose storage suitable
for the existing BIDCell working files.
