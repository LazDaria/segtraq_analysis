import torch

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available; refusing to run BIDCell on CPU.")

import os
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("NUMBA_CACHE_DIR", os.environ.get("TMPDIR", "/tmp") + "/numba-cache")
os.environ.setdefault("MPLCONFIGDIR", os.environ.get("TMPDIR", "/tmp") + "/matplotlib-cache")
os.environ["MPLBACKEND"] = "Agg"
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import sys

print("Python executable:", sys.executable)
print("PATH:", os.environ.get("PATH"))

import ruamel.yaml
print("ruamel location:", ruamel.yaml.__file__)

from ruamel.yaml import YAML

# Compatibility retained from the supplied working script.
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

from bidcell import BIDCellModel
from bidcell.model.predict import predict, fill_grid
from bidcell.model.postprocess_predictions import postprocess_predictions


yaml = YAML()
with open(snakemake.input.template) as handle:
    cfg = yaml.load(handle)

cfg["cpus"] = int(snakemake.threads)
cfg["files"]["data_dir"] = str(Path(snakemake.params.data_dir).resolve())
# The BIDCell code joins data_dir with fp_nuclei. Use a relative filename.
cfg["files"]["fp_nuclei"] = Path(snakemake.input.nuclei).name
cfg["files"]["fp_transcripts"] = str(Path(snakemake.input.transcripts).resolve())
cfg["files"]["fp_ref"] = str(Path(snakemake.input.reference).resolve())
cfg["files"]["fp_pos_markers"] = str(Path(snakemake.input.positive_markers).resolve())
cfg["files"]["fp_neg_markers"] = str(Path(snakemake.input.negative_markers).resolve())

cfg["training_params"]["total_epochs"] = int(snakemake.params.total_epochs)
cfg["training_params"]["total_steps"] = int(snakemake.params.total_steps)
cfg["testing_params"]["test_epoch"] = int(snakemake.params.test_epoch)
cfg["testing_params"]["test_step"] = int(snakemake.params.test_step)

Path(snakemake.params.data_dir).mkdir(parents=True, exist_ok=True)
runtime_config = Path(snakemake.params.runtime_config)

runtime_config.parent.mkdir(parents=True, exist_ok=True)

with open(runtime_config, "w") as handle:
    yaml.dump(cfg, handle)

model = BIDCellModel(runtime_config)
nuclei_file = Path(snakemake.input.nuclei).resolve()
if not nuclei_file.is_file():
    raise FileNotFoundError(nuclei_file)
if nuclei_file.parent != Path(snakemake.params.data_dir).resolve():
    raise ValueError("Xenium nuclear label TIFF must be in BIDCell data_dir")

# BIDCell skips calculating these values if its old CSV already exists.
# Rebuild them for the new nuclear seeds instead of using Cellpose results.
old_nuclear_expr = (
    Path(snakemake.params.data_dir)
    / model.config.files.dir_cgm / "nuclei" / model.config.files.fp_expr
)
if old_nuclear_expr.exists():
    print("Removing outdated nucleus expression matrix:", old_nuclear_expr)
    old_nuclear_expr.unlink()

print("Preprocessing with Xenium nuclear labels (skipping Cellpose)===========")
# Important: do NOT call model.segment_nuclei() or model.preprocess().
model.generate_expression_maps()
model.generate_patches()
model.make_cell_gene_mat(is_cell=False)
model.preannotate()
print("train===================")
model.train()
print("prediction==============")

# Run neural-network prediction only.
# This returns:
# .../model_outputs/<timestamp>/test_output
test_output_dir = predict(model.config)

# Get the exact timestamp used by prediction.
timestamp = Path(test_output_dir).parent.name
print("BIDCell timestamp:", timestamp)

# Combine shifted predictions.
fill_grid(model.config, timestamp)

# Generate the final connected segmentation.
postprocess_predictions(model.config, timestamp)

# Publish the exact prediction file, without copying the large TIFF.
segmentation = Path(test_output_dir) / (
    f"epoch_{cfg['testing_params']['test_epoch']}_"
    f"step_{cfg['testing_params']['test_step']}_connected.tif"
)
processed_transcripts = Path(snakemake.params.data_dir) / model.config.files.fp_transcripts_processed
for source, destination in (
    (segmentation, Path(snakemake.output.segmentation)),
    (processed_transcripts, Path(snakemake.output.transcripts)),
):
    source = source.resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source)

# Save the timestamp for the downstream cell-gene-matrix rule.
Path(snakemake.output.timestamp).write_text(timestamp + "\n")

print("Prediction and postprocessing complete.")
