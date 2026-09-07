from pathlib import Path

import zipfile

import requests


url = str(snakemake.params.bundle_url)

if not url or url.startswith("PASTE_"):
    raise ValueError(
        "Set downloads.xenium_bundle_url in config/config.yaml to the direct "
        "'Xenium Output Bundle' download URL from the 10x dataset page."
    )


xenium_dir = Path(snakemake.params.xenium_dir)
xenium_dir.mkdir(parents=True, exist_ok=True)

archive = xenium_dir / "xenium_output_bundle.zip"
tmp_archive = archive.with_suffix(".zip.part")


print(f"Downloading Xenium output bundle to {archive}")

with requests.get(url, stream=True, timeout=120) as response:
    response.raise_for_status()

    with tmp_archive.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
            if chunk:
                handle.write(chunk)

tmp_archive.replace(archive)


print(f"Extracting complete Xenium bundle to {xenium_dir}")

with zipfile.ZipFile(archive) as zf:
    zf.extractall(xenium_dir)


if not bool(snakemake.params.keep_archive):
    print(f"Removing archive {archive}")
    archive.unlink()