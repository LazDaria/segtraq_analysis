import sys
import os
import logging
import traceback
import yaml

logging.basicConfig(level=logging.DEBUG)
from bidcell import BIDCellModel

config_path = sys.argv[1]
scratch_dir = sys.argv[2] if len(sys.argv) > 2 else None

if scratch_dir:
    # Load and patch config to redirect data_dir and input files to scratch
    with open(config_path) as f:
        config = yaml.safe_load(f)

    config["files"]["data_dir"] = scratch_dir
    config["files"]["fp_dapi"] = os.path.join(scratch_dir, os.path.basename(config["files"]["fp_dapi"]))
    config["files"]["fp_transcripts"] = os.path.join(scratch_dir, os.path.basename(config["files"]["fp_transcripts"]))

    # Reference files: keep pointing to original (read-only, small)
    # or redirect if needed:
    # config["files"]["fp_ref"] = os.path.join(scratch_dir, "sc_reference_5k/sc_breast.csv")

    patched_config_path = os.path.join(scratch_dir, "bidcell_config_patched.yaml")
    with open(patched_config_path, "w") as f:
        yaml.dump(config, f)

    config_path = patched_config_path

model = BIDCellModel(config_path)

print("preprocessing===========")
model.segment_nuclei()
model.generate_expression_maps()
model.generate_patches()
model.make_cell_gene_mat(is_cell=False)
model.preannotate()
print("train==================")
model.train()
print("prediction================")
model.predict()
