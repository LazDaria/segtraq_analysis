from pathlib import Path
from shutil import copyfile

import numpy as np

# Compatibility for imgaug with NumPy >= 2.0.
if not hasattr(np, "sctypes"):
    def _numpy_types(*names):
        return [getattr(np, name) for name in names if hasattr(np, name)]

    np.sctypes = {
        "int": _numpy_types("int8", "int16", "int32", "int64"),
        "uint": _numpy_types("uint8", "uint16", "uint32", "uint64"),
        "float": _numpy_types("float16", "float32", "float64", "float128"),
        "complex": _numpy_types("complex64", "complex128", "complex256"),
        "others": _numpy_types("bool_", "bytes_", "str_", "object_"),
    }

if not hasattr(np, "VisibleDeprecationWarning") and hasattr(np, "exceptions"):
    np.VisibleDeprecationWarning = np.exceptions.VisibleDeprecationWarning

from ruamel.yaml import YAML
from bidcell import BIDCellModel
from bidcell.processing.cell_gene_matrix import make_cell_gene_mat


yaml = YAML()

# Start from the original BIDCell config template.
with open(snakemake.input.template) as handle:
    cfg = yaml.load(handle)

# Recreate the same paths/settings that run_bidcell.py uses.
cfg["cpus"] = int(snakemake.threads)
cfg["files"]["data_dir"] = str(Path(snakemake.params.data_dir).resolve())
cfg["files"]["fp_nuclei"] = "nuclei_xenium.tif"
cfg["files"]["fp_transcripts"] = str(Path(snakemake.input.transcripts).resolve())
cfg["files"]["fp_ref"] = str(Path(snakemake.input.reference).resolve())
cfg["files"]["fp_pos_markers"] = str(Path(snakemake.input.positive_markers).resolve())
cfg["files"]["fp_neg_markers"] = str(Path(snakemake.input.negative_markers).resolve())

cfg["training_params"]["total_epochs"] = int(snakemake.params.total_epochs)
cfg["training_params"]["total_steps"] = int(snakemake.params.total_steps)
cfg["testing_params"]["test_epoch"] = int(snakemake.params.test_epoch)
cfg["testing_params"]["test_step"] = int(snakemake.params.test_step)

# Write a dedicated config for the matrix job.
runtime_config = Path(snakemake.output.runtime_config)
runtime_config.parent.mkdir(parents=True, exist_ok=True)

with open(runtime_config, "w") as handle:
    yaml.dump(cfg, handle)

timestamp = Path(
    snakemake.input.timestamp
).read_text().strip()

print("BIDCell timestamp:", timestamp)
print("CPUs for cell-gene matrix:", snakemake.threads)

model = BIDCellModel(
    runtime_config
)

# BIDCell expects data_dir to be a pathlib.Path when validating timestamps.
model.config.files.data_dir = Path(model.config.files.data_dir)

make_cell_gene_mat(
    model.config,
    is_cell=True,
    timestamp=timestamp,
)

# Expose the selected run's matrix without altering its contents.
source = (
    Path(snakemake.params.data_dir) / model.config.files.dir_cgm
    / timestamp / model.config.files.fp_expr
).resolve(strict=True)
output = Path(snakemake.output.matrix)
output.parent.mkdir(parents=True, exist_ok=True)
# Use a fresh copy: a symlink retains the older source mtime and triggers reruns.
if output.is_symlink():
    output.unlink()
copyfile(source, output)
print("Cell-gene matrix complete:", output)