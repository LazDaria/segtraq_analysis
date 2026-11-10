import segtraq
import json
import time
import traceback
from datetime import datetime, timezone
 
import numpy as np
import pandas as pd
import spatialdata as sd
import anndata as ad
    
# --- Snakemake-injected objects -------------------------------------------
sdata_path = snakemake.input.sdata
metric_cfg = snakemake.params.metric_cfg
sample = snakemake.wildcards.sample
metric = snakemake.wildcards.metric
log_path = snakemake.log[0]
 
accessor = metric_cfg["accessor"]           # e.g. "bl"
function_name = metric_cfg["function"]      # e.g. "num_cells"
needs_h5ad = metric_cfg.get("needs_h5ad", False)
func_params = metric_cfg.get("params") or {}

def log(msg: str) -> None:
    with open(log_path, "a") as f:
        f.write(f"[{datetime.now(timezone.utc).isoformat()}] {msg}\n")
 
 
def result_to_dataframe(result) -> pd.DataFrame:
    """Normalize any SegTraQ return type into a DataFrame so every metric,
    regardless of whether it returns a DataFrame, a scalar, or a dict,
    produces the same shape of output file."""
    if isinstance(result, pd.DataFrame):
        return result
    if isinstance(result, dict):
        return pd.DataFrame([result])
    # scalars (int, float, np number), None, strings, etc.
    return pd.DataFrame({"value": [result]})
 

# --- Load data --------------------------------------------------------------
log(f"sample={sample} metric={metric} accessor={accessor} function={function_name}")
log(f"Reading SpatialData from {sdata_path}")

sdata = sd.read_zarr(sdata_path)
st = segtraq.SegTraQ(
    sdata,
    images_key=None,
    tables_area_key=None,
    points_background_id=0,
    tables_centroid_x_key="centroid_x",
    tables_centroid_y_key="centroid_y",
    tables_cell_id_key="cell",
    points_cell_id_key="assignment",
    points_gene_key="gene",
    shapes_cell_id_key="cell",
)

h5ad = None
if needs_h5ad:
    h5ad_path = getattr(snakemake.input, "h5ad", None)
    adata_ref = ad.read_h5ad(h5ad_path)
    st.run_label_transfer(adata_ref, ref_cell_type="celltype_major", ref_raw_counts_layer="raw")

# --- Resolve the method dynamically ----------------------------------------
accessor_obj = getattr(st, accessor)
func = getattr(accessor_obj, function_name)

# --- Run + time just the function call -------------------------------------
status = "ok"
error_msg = None
result = None

t0 = time.perf_counter()
try:
    result = func(**func_params)
except Exception as exc:
    status = "failed"
    error_msg = f"{type(exc).__name__}: {exc}"
    log("FAILED:\n" + traceback.format_exc())
runtime_s = time.perf_counter() - t0
 
log(f"status={status} runtime_s={runtime_s:.4f}")
 
# --- Write outputs ------------------------------------------------------
df = result_to_dataframe(result)
df.to_parquet(snakemake.output.table)
 
summary = {
    "sample": sample,
    "metric": metric,
    "accessor": accessor,
    "function": function_name,
    "params": func_params,
    "status": status,
    "error": error_msg,
    "function_runtime_s": runtime_s,
    "n_rows": len(df),
    "columns": list(df.columns),
}
 
with open(snakemake.output.result, "w") as f:
    json.dump(summary, f, indent=2, default=str)
 