"""Lightweight test of the Xenium polygon -> BIDCell label TIFF adapter.

Run from the pipeline root with: pytest -q tests/test_prepare_xenium_nuclei.py
Does not require real GEO data or a GPU.
"""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import tifffile


def test_convert_nuclear_polygons(tmp_path, monkeypatch):
    # Each Xenium vertex coordinate is measured in micrometers.
    scale = 0.2125

    def nucleus(cell, label, corners):
        return [
            {"cell_id": cell, "label_id": label,
             "vertex_x": x * scale, "vertex_y": y * scale}
            for x, y in corners
        ]

    polygons = nucleus("a-1", 42, [
        (8, 8), (15, 8), (15, 14), (8, 14), (8, 8)
    ]) + nucleus("b-1", 49, [
        (30, 20), (35, 20), (35, 27), (30, 27), (30, 20)
    ])
    monkeypatch.setattr(pd, "read_parquet", lambda _: pd.DataFrame(polygons))

    morphology = tmp_path / "morphology.ome.tif"
    config = tmp_path / "config.yaml"
    labels = tmp_path / "nuclei.tif"
    id_map = tmp_path / "mapping.csv"
    # 3-plane raw Xenium morphology, no maximum projection or MIP TIFF.
    tifffile.imwrite(morphology, np.zeros((3, 60, 80), dtype=np.uint16), photometric="minisblack")
    config.write_text("""affine:
  target_pix_um: 0.2125
  base_pix_x: 0.2125
  base_pix_y: 0.2125
  global_shift_x: 0
  global_shift_y: 0
transcripts:
  shift_to_origin: false
""")
    mock = SimpleNamespace(
        input=SimpleNamespace(template=str(config), morphology=str(morphology),
                              boundaries=str(tmp_path / "boundaries.parquet")),
        params=SimpleNamespace(pad_bottom=4),
        output=SimpleNamespace(nuclei=str(labels), id_map=str(id_map)),
    )
    root = Path(__file__).resolve().parents[1]
    runpy.run_path(
        str(root / "workflow/scripts/04-prepare_xenium_nuclei.py"),
        init_globals={"snakemake": mock},
    )

    nuclei = tifffile.imread(labels)
    assert nuclei.dtype == np.uint32
    assert nuclei.shape == (64, 80)
    assert nuclei[10, 10] == 1
    assert nuclei[24, 32] == 2
    assert nuclei[0, 0] == 0
    assert set(np.unique(nuclei)) == {0, 1, 2}
    df = pd.read_csv(id_map)
    assert df["xenium_cell_id"].tolist() == ["a-1", "b-1"]
    assert df["bidcell_nucleus_id"].tolist() == [1, 2]
