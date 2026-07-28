from pathlib import Path

import numpy as np
import pandas as pd
import spatialdata as sd

import argparse
import geopandas as gpd

from STpuppeteer.simulation import (
    MorphologySpec,
    SimulationConfig,
    SpotlessSimulator,
    make_celltype_specs,
    make_gene_programs,
)
import segtraq


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

SEED = 42
N_CELLS = 500

DRIFT_VALUES = np.arange(0.0, 0.81, 0.2)

CELLS_KEY = "cells"
NUCLEI_KEY = "nuclei"
POINTS_KEY = "transcripts"
TABLE_KEY = "counts"
CELL_ID_KEY = "cell_id"
TABLE_CELL_ID_KEY = "instance_id"
GENE_KEY = "feature_name"
CELLTYPE_KEY = "celltype"


CELL_TYPES = (
    "round_small",
    "round_medium",
    "round_large",
    "elongated_short",
    "elongated_long",
)

CELLTYPE_MORPHOLOGY = {
    "round_small": MorphologySpec(mean_area=14.0, elongation=1.0),
    "round_medium": MorphologySpec(mean_area=24.0, elongation=1.0),
    "round_large": MorphologySpec(mean_area=40.0, elongation=1.0),
    "elongated_short": MorphologySpec(mean_area=24.0, elongation=2.0),
    "elongated_long": MorphologySpec(mean_area=24.0, elongation=3.5),
}

def markers_from_sim(
    df: pd.DataFrame,
    feature_col: str = GENE_KEY,
    primary_program_col: str = "primary_program",
    exp_loading_suffix: str = "_exp_loading",
    exclude_programs: tuple[str, ...] = ("Universal", "none"),
) -> dict[str, dict[str, list[str]]]:
    """Derive positive and negative markers from STPuppeteer metadata."""
    exp_cols = [c for c in df.columns if c.endswith(exp_loading_suffix)]
    if not exp_cols:
        raise ValueError(f"No columns ending in {exp_loading_suffix!r} were found.")

    celltypes = [c[: -len(exp_loading_suffix)] for c in exp_cols]
    marker_df = df.loc[~df[primary_program_col].isin(exclude_programs)].copy()
    candidate_programs = marker_df[primary_program_col].unique().tolist()

    primary_program = {}
    for celltype in celltypes:
        exp_col = f"{celltype}{exp_loading_suffix}"
        scores = {
            program: marker_df.loc[
                marker_df[primary_program_col] == program, exp_col
            ].mean()
            for program in candidate_programs
        }
        primary_program[celltype] = max(scores, key=scores.get)

    markers = {}
    for celltype, program in primary_program.items():
        other_programs = {
            p for ct, p in primary_program.items() if ct != celltype and p != program
        }
        markers[celltype] = {
            "positive": marker_df.loc[
                marker_df[primary_program_col] == program, feature_col
            ].tolist(),
            "negative": marker_df.loc[
                marker_df[primary_program_col].isin(other_programs), feature_col
            ].tolist(),
        }
    return markers

def get_shapes_frame(sdata: sd.SpatialData) -> gpd.GeoDataFrame:
    """Return cell polygons with unique string cell IDs."""
    shapes = sdata.shapes[CELLS_KEY].copy()
    if CELL_ID_KEY not in shapes.columns:
        shapes[CELL_ID_KEY] = shapes.index
    shapes[CELL_ID_KEY] = shapes[CELL_ID_KEY].astype(str)
    shapes = shapes.drop(columns=["index", "level_0"], errors="ignore") # not necessary
    shapes = shapes.reset_index(drop=True)
    if not shapes[CELL_ID_KEY].is_unique:
        raise ValueError("Cell shape IDs are not unique.")
    return gpd.GeoDataFrame(shapes, geometry="geometry", crs=shapes.crs)

def ensure_celltypes_in_table(sdata: sd.SpatialData) -> None:
    """Map cell types from cell polygons into the count-table observations."""
    shapes = get_shapes_frame(sdata)
    if CELLTYPE_KEY not in shapes.columns:
        raise KeyError(f"Cell shapes do not contain {CELLTYPE_KEY!r}.")

    table = sdata.tables[TABLE_KEY]
    celltype_map = shapes.set_index(CELL_ID_KEY)[CELLTYPE_KEY]
    obs_ids = table.obs[TABLE_CELL_ID_KEY].astype(str)
    mapped = obs_ids.map(celltype_map)
    if mapped.isna().any():
        missing = obs_ids[mapped.isna()].unique()[:10].tolist()
        raise ValueError(f"Could not map cell types for IDs such as {missing}.")
    table.obs[CELLTYPE_KEY] = pd.Categorical(mapped.to_numpy())


def initialize_segtraq(sdata: sd.SpatialData) -> segtraq.SegTraQ:
    """Initialize SegTraQ exactly as in the morphology sweep."""
    return segtraq.SegTraQ(
        sdata,
        images_key=None,
        shapes_key=CELLS_KEY,
        nucleus_shapes_key=NUCLEI_KEY,
        tables_key=TABLE_KEY,
        tables_cell_id_key=TABLE_CELL_ID_KEY,
        points_key=POINTS_KEY,
        points_background_id=None,
        points_cell_id_key=CELL_ID_KEY,
        points_gene_key=GENE_KEY,
        tables_area_key=None,
        tables_centroid_x_key=None,
        tables_centroid_y_key=None,
        filter_kwargs={"min_qv": None},
    )


def run_segtraq(
    st: segtraq.SegTraQ,
    markers: dict[str, dict[str, list[str]]],
) -> None:
    """Run the same SegTraQ modules as in the morphology sweep."""
    st.run_baseline()
    st.run_clustering_stability(purity_kwargs={"resolution": 0.2}, ari_kwargs={"resolution": 0.2},
                                connectedness_kwargs={"resolution": 0.2}, silhouette_kwargs={"resolution": 0.2})
    st.run_region_similarity()
    st.run_supervised(cell_type_key=CELLTYPE_KEY, markers=markers)
    st.run_point_statistics()


def analyze_and_write(
    sdata: sd.SpatialData,
    name: str,
    output_dir: Path,
    markers: dict[str, dict[str, list[str]]],
) -> tuple[sd.SpatialData, segtraq.SegTraQ]:
    """Run SegTraQ and write the analyzed SpatialData object."""
    ensure_celltypes_in_table(sdata)
    st = initialize_segtraq(sdata)
    run_segtraq(st, markers=markers)
    st.sdata.write(output_dir / f"{name}.zarr", overwrite=True)
    return st.sdata

def create_simulation(
    drift: float,
    output_dir: Path,
    seed: int = SEED,
) -> tuple[sd.SpatialData, pd.DataFrame]:
    """Simulate one dataset with a specified cell-type mixing drift."""
    programs, gene_names = make_gene_programs(
        n_programs=len(CELL_TYPES),
        n_genes_per_program=50,
        n_hk_genes=50,
        # overlap uses the STPuppeteer default
        seed=seed,
    )

    cell_type_specs = make_celltype_specs(
        cell_types=list(CELL_TYPES),
        proportions=[1 / len(CELL_TYPES)] * len(CELL_TYPES),
        program_names=[program.name for program in programs],
        drift=float(drift),
        seed=seed,
    )

    config = SimulationConfig(
        n_cells=N_CELLS,
        seed=seed,
        programs=programs,
        gene_names=gene_names,
        cell_type_specs=cell_type_specs,
        celltype_morphology=CELLTYPE_MORPHOLOGY,
        default_morphology=MorphologySpec.default(),
        leakage_by_celltype=0.0,
    )

    simulator = SpotlessSimulator(config)
    simulator.run_full_simulation()

    temporary_path = output_dir / (
        f"_temporary_drift_{drift:.1f}".replace(".", "_") + ".zarr"
    )

    sdata = simulator.save_spatialdata(
        temporary_path,
        overwrite=True,
    )

    return sdata, simulator.gpar_df.copy()

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Simulate increasing cell-type mixing and run SegTraQ."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/drift_sweep"),
        help="Directory in which analyzed SpatialData objects are saved.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed used for all simulations.",
    )

    return parser.parse_args()


def run_sweep(
    output_dir: Path,
    seed: int = SEED,
):
    """Run the complete drift sweep and save analyzed SpatialData objects."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for drift in DRIFT_VALUES:
        name = f"drift_{drift:.1f}".replace(".", "_")

        print(f"\nRunning {name}")

        sdata, gpar_df = create_simulation(
            drift=float(drift),
            output_dir=output_dir,
            seed=seed,
        )

        markers = markers_from_sim(gpar_df)

        analyze_and_write(
            sdata=sdata,
            name=name,
            output_dir=output_dir,
            markers=markers,
        )

        print(f"Saved {output_dir / f'{name}.zarr'}")

def main() -> None:
    args = parse_args()
    run_sweep(args.output_dir, seed=args.seed)

if __name__ == "__main__":
    main()