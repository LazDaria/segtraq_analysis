from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

plt.style.use("ggplot")

df = pd.read_csv(snakemake.input[0])

outdir = Path("results/plots")
outdir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Runtime vs memory
# ------------------------------------------------------------------

# User-configurable annotation thresholds
RUNTIME_THRESHOLD = 60  # seconds
MEMORY_THRESHOLD = 3000  # MB

fig, ax = plt.subplots(figsize=(8, 6))

# Assign one color per accessor
accessors = sorted(df["accessor"].dropna().unique())
cmap = plt.get_cmap("tab10")
colors = {
    accessor: cmap(i % cmap.N)
    for i, accessor in enumerate(accessors)
}

# Plot each accessor separately
for accessor, sub in df.groupby("accessor"):
    ax.scatter(
        sub["function_runtime_s"],
        sub["max_rss_mb"],
        alpha=0.7,
        color=colors[accessor],
        label=accessor,
    )

    # Annotate outliers
    outliers = sub[
        (sub["function_runtime_s"] > RUNTIME_THRESHOLD)
        | (sub["max_rss_mb"] > MEMORY_THRESHOLD)
    ]

    for _, row in outliers.iterrows():
        # Prefer metric name for labels if available
        label = row.get("metric", row.name)
        ax.annotate(
            label,
            (row["function_runtime_s"], row["max_rss_mb"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )

ax.axvline(
    RUNTIME_THRESHOLD,
    color="grey",
    linestyle="--",
    linewidth=1,
    alpha=0.6,
)

ax.axhline(
    MEMORY_THRESHOLD,
    color="grey",
    linestyle="--",
    linewidth=1,
    alpha=0.6,
)

ax.set_xlabel("Runtime (s)")
ax.set_ylabel("Peak RSS (MB)")
ax.set_title("Runtime vs memory")

ax.legend(
    title="Accessor",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8,
)

fig.tight_layout()
fig.savefig(snakemake.output.scatter, dpi=300)
plt.close(fig)