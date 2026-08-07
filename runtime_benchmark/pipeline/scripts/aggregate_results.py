"""Aggregate per-(sample, metric) result JSONs + Snakemake benchmark TSVs
into a single tidy summary CSV."""
 
import json
import os
 
import pandas as pd
 
records = []
 
for result_path in snakemake.input.results:
    with open(result_path) as f:
        record = json.load(f)
 
    # results/{sample}/{metric}/result.json -> benchmarks/{sample}/{metric}.tsv
    sample = record["sample"]
    metric = record["metric"]
    bench_path = os.path.join("benchmarks", sample, f"{metric}.tsv")
 
    if os.path.exists(bench_path):
        bench = pd.read_csv(bench_path, sep="\t").iloc[0].to_dict()
        # Snakemake's benchmark columns: s, h:m:s, max_rss, max_vms, max_uss,
        # max_pss, io_in, io_out, mean_load, cpu_time
        record["rule_wall_clock_s"] = bench.get("s")
        record["max_rss_mb"] = bench.get("max_rss")
        record["cpu_time_s"] = bench.get("cpu_time")
 
    records.append(record)

summary = pd.json_normalize(records)
summary = summary.sort_values(["metric", "sample"]).reset_index(drop=True)
summary.to_csv(snakemake.output[0], index=False)