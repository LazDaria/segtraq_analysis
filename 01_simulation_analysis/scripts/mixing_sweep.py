#!/usr/bin/env python3
"""Simulate progressive expression mixing between cell types and run SegTraQ.

Writes ``baseline.zarr`` and ``mixing_<m>.zarr`` for every mixing fraction to
``<output_dir>`` and a ``manifest.csv`` listing them.
"""

import shutil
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
    CellTypeSpec,
    make_celltype_specs,
    make_gene_programs,
)
import segtraq
from anndata import AnnData

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

SEED = 42
N_CELLS = 500

MIXING_VALUES = (0.0, 0.1, 0.2, 0.3, 0.4)
ACTIVATION_SD = 0.10
MIXING_STRENGTHS = (0.35, 0.50, 0.65, 0.80)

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

# Fixed mixing partners; round_large is not mixed
PARTNER = {
    "round_small": "round_medium",
    "round_medium": "round_small",
    "elongated_short": "elongated_long",
    "elongated_long": "elongated_short",
}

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
    adata_ref: AnnData,
) -> None:
    """Run the same SegTraQ modules as in the morphology sweep."""
    st.run_baseline()
    st.run_clustering_stability(
        adata_ref=adata_ref, 
        ref_cell_type=CELLTYPE_KEY,
        purity_kwargs={"resolution": 0.2},
        ari_kwargs={"resolution": 0.2},
    )
    st.run_region_similarity()
    st.run_supervised(markers=markers, adata_ref=adata_ref, ref_cell_type=CELLTYPE_KEY, run_rctd=True)
    st.run_point_statistics()


def analyze_and_write(
    sdata: sd.SpatialData,
    name: str,
    output_dir: Path,
    adata_ref: AnnData,
    markers: dict[str, dict[str, list[str]]],
) -> tuple[sd.SpatialData, segtraq.SegTraQ]:
    """Run SegTraQ and write the analyzed SpatialData object."""
    ensure_celltypes_in_table(sdata)
    st = initialize_segtraq(sdata)
    run_segtraq(st, markers=markers, adata_ref=adata_ref)
    st.sdata.write(output_dir / f"{name}.zarr", overwrite=True)
    return st.sdata

def _balanced_original_celltypes(
    n_cells: int,
    seed: int,
) -> np.ndarray:
    """Return balanced original cell-type labels in reproducible random order."""
    n_celltypes = len(CELL_TYPES)
    counts = np.full(n_celltypes, n_cells // n_celltypes, dtype=int)
    counts[: n_cells % n_celltypes] += 1

    labels = np.concatenate(
        [
            np.repeat(celltype, count)
            for celltype, count in zip(CELL_TYPES, counts)
        ]
    )

    rng = np.random.default_rng(seed)
    rng.shuffle(labels)
    return labels


def make_cell_expression_states(
    mixing: float,
    n_cells: int = N_CELLS,
    seed: int = SEED,
    activation_sd: float = ACTIVATION_SD,
    mixing_strengths: tuple[float, ...] = MIXING_STRENGTHS,
    original_labels: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[str, CellTypeSpec],
    dict[str, str],
    dict[str, MorphologySpec],
]:
    """Create cell-specific intermediate expression states.

    ``mixing`` is the fraction of cells whose expression profile is moved
    between its original cell-type program and the program of another cell
    type. The affected cells, their target cell type, and their interpolation
    strength are fixed by ``seed`` across the complete sweep. Therefore
    increasing ``mixing`` adds progressively more ambiguous cells rather than
    moving all cell-type centroids together.

    Temporary expression-state labels are used only internally by
    STPuppeteer. They are mapped back to the original biological cell type
    before the SpatialData object is saved.
    """
    if not 0.0 <= mixing <= 1.0:
        raise ValueError(f"mixing must be in [0, 1], got {mixing}")
    if activation_sd < 0.0:
        raise ValueError("activation_sd must be >= 0")
    if not mixing_strengths:
        raise ValueError("mixing_strengths must contain at least one value")
    if any(not 0.0 < value < 1.0 for value in mixing_strengths):
        raise ValueError("All mixing_strengths must lie strictly between 0 and 1")

    rng = np.random.default_rng(seed)

    if original_labels is None:
        original_labels = _balanced_original_celltypes(
            n_cells=n_cells,
            seed=seed,
        )
    else:
        original_labels = np.asarray(original_labels, dtype=str)
        if len(original_labels) != n_cells:
            raise ValueError(
                f"Expected {n_cells} original labels, got {len(original_labels)}."
            )

    # Draw these once deterministically from the seed. Recreating this function
    # for every sweep value therefore gives a nested perturbation:
    # cells mixed at m=0.2 are also mixed at m=0.3, etc.
    mixing_rank = rng.random(n_cells)
    strength_idx = rng.integers(
        0,
        len(mixing_strengths),
        size=n_cells,
    )

    celltype_to_idx = {
        celltype: idx
        for idx, celltype in enumerate(CELL_TYPES)
    }

    target_idx = np.full(n_cells, -1, dtype=int)
    for i, origin in enumerate(original_labels):
        if origin in PARTNER:
            target_idx[i] = celltype_to_idx[PARTNER[origin]]

    is_mixed = (mixing_rank < mixing) & (target_idx >= 0)

    state_labels = original_labels.astype(object).copy()
    state_to_origin: dict[str, str] = {}
    state_to_activation: dict[str, np.ndarray] = {}

    n_specific = len(CELL_TYPES)

    for i, origin in enumerate(original_labels):
        origin_idx = celltype_to_idx[origin]

        if is_mixed[i]:
            target = CELL_TYPES[target_idx[i]]
            target_program_idx = target_idx[i]
            lam = float(mixing_strengths[strength_idx[i]])

            state = (
                f"{origin}__to__{target}"
                f"__lambda_{lam:.2f}"
            )

            activation = np.zeros(n_specific + 1, dtype=float)
            activation[origin_idx] = 1.0 - lam
            activation[target_program_idx] = lam
            activation[-1] = 1.0  # Universal program
        else:
            state = origin
            activation = np.zeros(n_specific + 1, dtype=float)
            activation[origin_idx] = 1.0
            activation[-1] = 1.0

        state_labels[i] = state
        state_to_origin[state] = origin
        state_to_activation[state] = activation

    state_counts = pd.Series(state_labels).value_counts(sort=False)

    variability = np.full(n_specific + 1, activation_sd, dtype=float)
    # variability = np.where(
    #     state_to_activation[state] > 0,
    #     ACTIVATION_SD,
    #     0.0,
    # )
    variability[-1] = 0.0  # keep Universal program fixed

    cell_type_specs: dict[str, CellTypeSpec] = {}
    state_morphology: dict[str, MorphologySpec] = {}

    for state, count in state_counts.items():
        origin = state_to_origin[state]

        cell_type_specs[state] = CellTypeSpec(
            name=state,
            n_cells=int(count),
            program_activations=state_to_activation[state].tolist(),
            program_variability=variability.tolist(),
        )
        state_morphology[state] = CELLTYPE_MORPHOLOGY[origin]

    return (
        original_labels,
        state_labels.astype(str),
        cell_type_specs,
        state_to_origin,
        state_morphology,
    )


def create_baseline(
    output_dir: Path,
    seed: int = SEED,
) -> tuple[
    sd.SpatialData,
    pd.DataFrame,
    list,
    list,
    np.ndarray,
    list[str],
]:
    """Create the pristine baseline used as the reference for the mixing sweep.

    The baseline matches the morphology-sweep baseline:
    - disjoint gene programs
    - no drift
    - no activation variability
    - no foreign-marker baseline expression
    - no leakage
    - essentially no overdispersion

    The realized cell and nucleus polygons are returned and reused unchanged
    for every mixing condition.
    """
    programs, gene_names = make_gene_programs(
        n_programs=5,
        n_genes_per_program=50,
        n_hk_genes=50,
        overlap=0,
        seed=seed,
    )

    cell_type_specs = make_celltype_specs(
        cell_types=list(CELL_TYPES),
        proportions=[0.2] * len(CELL_TYPES),
        program_names=[program.name for program in programs],
        variability_fraction=np.zeros((len(CELL_TYPES), 1)),
        drift=0,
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
        expression_baseline=0,
        leakage_by_celltype=0.0,
        # overdispersion_cv=1e-6,
        # overdispersion_exponent=0.0,
    )

    simulator = SpotlessSimulator(config)

    simulator.generate_gene_parameters()
    simulator.initialize_cells()
    simulator.simulate_counts()
    simulator.simulate_transcript_locations()

    temporary_path = output_dir / "_temporary_baseline.zarr"
    sdata = simulator.save_spatialdata(
        temporary_path,
        overwrite=True,
    )

    # Reuse exactly these realized cells/nuclei in every mixing condition.
    cell_polygons = simulator.cell_gdf["cell_geometry"].tolist()
    nucleus_polygons = simulator.cell_gdf["nucleus_geometry"].tolist()
    original_labels = simulator.cell_gdf[CELLTYPE_KEY].astype(str).to_numpy()
    cell_ids = simulator.cell_gdf[CELL_ID_KEY].astype(str).tolist()

    return (
        sdata,
        simulator.gpar_df.copy(),
        cell_polygons,
        nucleus_polygons,
        original_labels,
        cell_ids,
    )


def create_simulation(
    mixing: float,
    output_dir: Path,
    cell_polygons: list,
    nucleus_polygons: list,
    original_labels: np.ndarray,
    cell_ids: list[str],
    seed: int = SEED,
) -> tuple[sd.SpatialData, pd.DataFrame]:
    """Simulate one expression-mixing condition on the fixed baseline geometry."""
    programs, gene_names = make_gene_programs(
        n_programs=5,
        n_genes_per_program=50,
        n_hk_genes=50,
        overlap=0,
        seed=seed,
    )

    (
        _,
        state_labels,
        cell_type_specs,
        state_to_origin,
        state_morphology,
    ) = make_cell_expression_states(
        mixing=mixing,
        n_cells=N_CELLS,
        seed=seed,
        original_labels=original_labels,
    )

    config = SimulationConfig(
        n_cells=N_CELLS,
        seed=seed,
        programs=programs,
        gene_names=gene_names,
        cell_type_specs=cell_type_specs,
        celltype_morphology=state_morphology,
        default_morphology=MorphologySpec.default(),
        expression_baseline=0,
        leakage_by_celltype=0.0,
        # overdispersion_cv=1e-6,
        # overdispersion_exponent=0.0,
    )

    simulator = SpotlessSimulator(config)

    # Generate expression parameters, but reuse the exact cell/nucleus geometry
    # from the pristine baseline. Temporary state labels are used only for
    # expression simulation.
    simulator.generate_gene_parameters()
    simulator.load_polygons(
        cell_polygons=cell_polygons,
        nucleus_polygons=nucleus_polygons,
        cell_types=state_labels,
        cell_ids=cell_ids,
    )
    simulator.simulate_counts()

    # Restore biological labels before transcript placement/saving.
    simulator.cell_gdf[CELLTYPE_KEY] = original_labels
    simulator.simulate_transcript_locations()

    temporary_path = output_dir / (
        f"_temporary_mixing_{mixing:.1f}".replace(".", "_") + ".zarr"
    )

    sdata = simulator.save_spatialdata(
        temporary_path,
        overwrite=True,
    )

    return sdata, simulator.gpar_df.copy()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Simulate a progressively increasing fraction of transcriptionally mixed cells and run SegTraQ."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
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
    """Run a pristine baseline plus a fixed-geometry progressive mixing sweep."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # Pristine baseline
    # Markers and fixed geometry are derived ONCE from this simulation
    # -------------------------------------------------------------
    print("\nRunning baseline")

    (
        baseline_sdata,
        baseline_gpar_df,
        cell_polygons,
        nucleus_polygons,
        original_labels,
        cell_ids,
    ) = create_baseline(
        output_dir=output_dir,
        seed=seed,
    )

    markers = markers_from_sim(baseline_gpar_df)

    # Copy the unprocessed baseline counts before SegTraQ touches the object, so
    # every condition uses the same raw reference (as in the other sweeps).
    ensure_celltypes_in_table(baseline_sdata)
    adata_ref = baseline_sdata.tables[TABLE_KEY].copy()

    analyze_and_write(
        sdata=baseline_sdata,
        name="baseline",
        output_dir=output_dir,
        markers=markers,
        adata_ref=adata_ref,
    )
    manifest_rows = [{"experiment": "baseline", "path": str(output_dir / "baseline.zarr")}]

    print(f"Saved {output_dir / 'baseline.zarr'}")

    # -------------------------------------------------------------
    # Perturbations:
    # fraction of transcriptionally mixed cells increases from 0.0 to 0.4.
    # Cell/nucleus geometry and all nuisance parameters remain fixed.
    # -------------------------------------------------------------
    for mixing in MIXING_VALUES:
        mixing = float(mixing)

        name = f"mixing_{mixing:.1f}"

        print(f"\nRunning {name}")

        sdata, _ = create_simulation(
            mixing=mixing,
            output_dir=output_dir,
            cell_polygons=cell_polygons,
            nucleus_polygons=nucleus_polygons,
            original_labels=original_labels,
            cell_ids=cell_ids,
            seed=seed,
        )

        # Reuse baseline markers
        analyze_and_write(
            sdata=sdata,
            name=name,
            output_dir=output_dir,
            markers=markers,
            adata_ref=adata_ref,
        )
        manifest_rows.append({"experiment": name, "path": str(output_dir / f"{name}.zarr")})

        print(f"Saved {output_dir / f'{name}.zarr'}")

    # Unprocessed simulations are no longer needed once all conditions are written.
    for temporary in output_dir.glob("_temporary_*.zarr"):
        shutil.rmtree(temporary)

    # Written last: Snakemake uses this file as the completion sentinel.
    pd.DataFrame(manifest_rows).to_csv(output_dir / "manifest.csv", index=False)

def main() -> None:
    args = parse_args()
    run_sweep(args.output_dir, seed=args.seed)

if __name__ == "__main__":
    main()