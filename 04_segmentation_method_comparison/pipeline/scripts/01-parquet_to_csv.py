from pathlib import Path

import pyarrow.parquet as pq

parquet = pq.ParquetFile(snakemake.input.parquet)
output = snakemake.output.csv
Path(output).parent.mkdir(parents=True, exist_ok=True)
first = True
for batch in parquet.iter_batches(batch_size=int(snakemake.params.batch_size)):
    df = batch.to_pandas()
    df.to_csv(
        output,
        mode="w" if first else "a",
        header=first,
        index=False,
        compression="gzip",
    )
    first = False
