# Slurm notes

The Snakefile declares `threads`, `mem_mb`, `runtime`, `gpu`, `gpu_mem_mb`, and
`disk_mb` resources. Use your site's existing Snakemake Slurm profile/executor
so those resources are translated into your cluster's partitions/GRES syntax.

For `run_bidcell`, the intended allocation is approximately:

- 32 CPU cores
- 100 GB RAM
- 1 GPU with at least 48 GB VRAM (the validated run used ~37 GB during prediction)
- up to 3 days walltime (adjust locally)
- at least 3.5-4 TB free scratch/work space

Do not interpret `disk_mb` as a guarantee that Slurm reserves scratch space;
many clusters do not schedule disk as a consumable resource. Check free space
before launching the full workflow.
