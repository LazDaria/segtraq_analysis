
from pathlib import Path
import gzip
import json
import shutil
import subprocess

import requests


# --------------------------------------------------
# Configuration
# --------------------------------------------------

geo_accession = str(snakemake.params.geo_accession)
geo_sample = str(snakemake.params.geo_sample)
geo_sample_name = str(snakemake.params.geo_sample_name)
geo_base_url = str(snakemake.params.geo_base_url).rstrip("/")

gene_panel_url = str(snakemake.params.gene_panel_url)
keep_archive = bool(
    getattr(snakemake.params, "keep_archive", False)
)

xenium_dir = Path(snakemake.params.xenium_dir)
xenium_dir.mkdir(parents=True, exist_ok=True)

gene_panel_path = xenium_dir / "gene_panel.json"

# GEO archive URL
gse_group = geo_accession[:-3] + "nnn"

archive_url = (
    f"{geo_base_url}/series/{gse_group}/"
    f"{geo_accession}/suppl/{geo_accession}_RAW.tar"
)

# Store the complete archive outside the Xenium folder
archive_path = (
    xenium_dir.parent / f"{geo_accession}_RAW.tar"
)

# Temporary directory for selected sample files
extract_dir = (
    xenium_dir.parent / f".{geo_sample_name}_extracted"
)

# Match GEO filenames for the selected sample
pattern = f"*_{geo_sample_name}_*"
prefix = f"{geo_sample}_{geo_sample_name}_"


# --------------------------------------------------
# Download gene_panel.json
# --------------------------------------------------

def download_gene_panel():
    if gene_panel_path.exists():
        try:
            with gene_panel_path.open() as handle:
                json.load(handle)

            print("Skipping existing gene_panel.json")
            return

        except (ValueError, OSError):
            print("Existing gene_panel.json is invalid, downloading again")

    print(f"Downloading gene_panel.json from {gene_panel_url}")

    tmp_path = gene_panel_path.with_name(
        gene_panel_path.name + ".part"
    )

    try:
        response = requests.get(gene_panel_url, timeout=120)
        response.raise_for_status()

        # Validate JSON before saving
        response.json()

        tmp_path.write_bytes(response.content)
        tmp_path.replace(gene_panel_path)

    finally:
        tmp_path.unlink(missing_ok=True)


# --------------------------------------------------
# Download GEO archive with resume support
# --------------------------------------------------

def download_archive():
    print(f"Downloading GEO archive: {archive_url}")
    print(f"Destination: {archive_path}")

    subprocess.run(
        [
            "wget",
            "--continue",
            "--tries=10",
            "--timeout=600",
            "--output-document",
            str(archive_path),
            archive_url,
        ],
        check=True,
    )


# --------------------------------------------------
# Extract only the selected sample
# --------------------------------------------------

def extract_sample():
    if extract_dir.exists():
        shutil.rmtree(extract_dir)

    extract_dir.mkdir(parents=True)

    print(f"Extracting sample: {geo_sample_name}")
    print(f"Pattern: {pattern}")

    subprocess.run(
        [
            "tar",
            "-xf",
            str(archive_path),
            "-C",
            str(extract_dir),
            "--wildcards",
            pattern,
        ],
        check=True,
    )


# --------------------------------------------------
# Rename and decompress GEO files
# --------------------------------------------------

def unpack_sample():
    files = sorted(
        p for p in extract_dir.rglob("*")
        if p.is_file() and p.name.startswith(prefix)
    )

    if not files:
        raise ValueError(
            f"No files found for {geo_sample_name} "
            f"({geo_sample}) in the GEO archive."
        )

    print(f"Found {len(files)} files for {geo_sample_name}")

    for source_path in files:
        filename = source_path.name

        # Remove GEO-specific filename prefix
        output_name = filename.removeprefix(prefix)

        compressed = output_name.endswith(".gz")

        if compressed:
            output_name = output_name[:-3]

        # Move morphology focus images into their folder
        if (
            output_name.startswith("morphology_focus_")
            and output_name.endswith(".ome.tif")
        ):
            output_path = (
                xenium_dir / "morphology_focus" / output_name
            )
        else:
            output_path = xenium_dir / output_name

        output_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        if (
            output_path.exists()
            and output_path.stat().st_size > 0
        ):
            print(f"Skipping existing file: {output_path}")
            continue

        tmp_path = output_path.with_name(
            output_path.name + ".part"
        )

        print(f"Processing {filename} -> {output_path}")

        try:
            if compressed:
                with gzip.open(source_path, "rb") as src:
                    with tmp_path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
            else:
                shutil.copyfile(source_path, tmp_path)

            tmp_path.replace(output_path)

        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise


# --------------------------------------------------
# Main
# --------------------------------------------------

required_data = [
    Path(path) for name, path in snakemake.output.items()
    if name != "gene_panel"
]

data_complete = all(
    p.exists() and p.stat().st_size > 0
    for p in required_data
)

if data_complete:
    print("Required Xenium data already present.")
    print("Skipping GEO archive download and extraction.")

else:
    # Download full GEO archive (resumable)
    download_archive()

    # Extract only requested sample
    try:
        extract_sample()
        unpack_sample()
    finally:
        if extract_dir.exists():
            shutil.rmtree(extract_dir)

# Download gene panel separately
download_gene_panel()


# --------------------------------------------------
# Validate outputs
# --------------------------------------------------

required_files = required_data + [gene_panel_path]

missing_files = [
    p for p in required_files
    if not p.exists() or p.stat().st_size == 0
]

if missing_files:
    raise FileNotFoundError(
        "Required Xenium files missing:\n"
        + "\n".join(str(p) for p in missing_files)
    )


# --------------------------------------------------
# Cleanup
# --------------------------------------------------

if not keep_archive and archive_path.exists():
    print(f"Removing GEO archive: {archive_path}")
    archive_path.unlink()


# --------------------------------------------------
# Done
# --------------------------------------------------

print(f"Download complete: {xenium_dir}")

for path in sorted(xenium_dir.rglob("*")):
    if path.is_file():
        print(
            f"  {path.relative_to(xenium_dir)}: "
            f"{path.stat().st_size / 1024**2:.1f} MB"
        )
