"""Supply the metadata missing from the GEO deposit for downstream readers."""
import json
from pathlib import Path

output = Path(snakemake.output.experiment)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps({
    "analysis_sw_version": str(snakemake.params.version),
    "pixel_size": float(snakemake.params.pixel_size),
}) + "\n")
