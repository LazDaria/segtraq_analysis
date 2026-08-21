from pathlib import Path
import shutil
import tempfile
import zipfile
import requests

url = str(snakemake.params.bundle_url)
if not url or url.startswith("PASTE_"):
    raise ValueError(
        "Set downloads.xenium_bundle_url in config/config.yaml to the direct "
        "'Xenium Output Bundle' download URL from the 10x dataset page."
    )

outputs = {
    "transcripts.parquet": Path(snakemake.output.transcripts),
    "morphology.ome.tif": Path(snakemake.output.morphology),
    "gene_panel.json": Path(snakemake.output.gene_panel),
}
for path in outputs.values():
    path.parent.mkdir(parents=True, exist_ok=True)

archive = outputs["transcripts.parquet"].parent / "xenium_output_bundle.zip"
tmp_archive = archive.with_suffix(".zip.part")

print(f"Downloading Xenium output bundle to {archive}")
with requests.get(url, stream=True, timeout=120) as response:
    response.raise_for_status()
    with tmp_archive.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
            if chunk:
                handle.write(chunk)
tmp_archive.replace(archive)

with zipfile.ZipFile(archive) as zf:
    members = zf.namelist()
    for basename, destination in outputs.items():
        matches = [m for m in members if Path(m).name == basename]
        if not matches:
            raise FileNotFoundError(
                f"{basename} was not found in the Xenium bundle. "
                f"Available archive contains {len(members)} members."
            )
        if len(matches) > 1:
            # Prefer a standard outs/ member when available.
            outs_matches = [m for m in matches if "/outs/" in f"/{m}"]
            member = outs_matches[0] if outs_matches else matches[0]
        else:
            member = matches[0]
        print(f"Extracting {member} -> {destination}")
        with zf.open(member) as src, destination.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)

if not bool(snakemake.params.keep_archive):
    archive.unlink()
