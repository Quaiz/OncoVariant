#!/usr/bin/env python
"""
Convert CSV dataset files (filtered_variants.csv and sequences.csv) 
into a single, highly-compressed, high-performance Parquet dataset (processed/dataset.parquet).
Extracts MAF floating point values during conversion to speed up deep learning data loading.
"""
import os
import csv
import time
from pathlib import Path
from tqdm import tqdm
import pyarrow as pa
import pyarrow.parquet as pq

def parse_maf(attributes: str) -> float:
    """Parse Global Minor Allele Frequency (MAF) from GVF attributes string."""
    for item in attributes.split(';'):
        if '=' in item:
            key, val = item.split('=', 1)
            if key == 'global_minor_allele_frequency':
                try:
                    return float(val.split('|')[1])
                except (IndexError, ValueError):
                    pass
            elif key in ('AFR', 'EUR', 'AMR', 'EAS', 'SAS'):
                try:
                    return float(val)
                except ValueError:
                    pass
    return 0.0

def convert_to_parquet(chunk_size: int = 100000) -> None:
    base_dir = Path(__file__).resolve().parent.parent
    var_path = base_dir / "processed" / "filtered_variants.csv"
    seq_path = base_dir / "processed" / "sequences.csv"
    output_parquet = base_dir / "processed" / "dataset.parquet"

    if not var_path.exists() or not seq_path.exists():
        raise FileNotFoundError("Source CSV files not found in processed directory.")

    print(f"Starting conversion of CSV files to Parquet...")
    print(f"Reading from:\n  - {var_path}\n  - {seq_path}")
    print(f"Writing to: {output_parquet}")

    # PyArrow Schema definition
    schema = pa.schema([
        ('chrom', pa.string()),
        ('pos', pa.int64()),
        ('strand', pa.string()),
        ('ref_seq', pa.string()),
        ('alt_seq', pa.string()),
        ('maf', pa.float32())
    ])

    writer = pq.ParquetWriter(str(output_parquet), schema, compression='zstd')

    t0 = time.time()
    total_rows = 0
    skipped_rows = 0

    with open(var_path, 'r', newline='') as var_file, open(seq_path, 'r', newline='') as seq_file:
        var_reader = csv.reader(var_file)
        seq_reader = csv.reader(seq_file)

        # Read and skip headers
        var_header = next(var_reader)
        seq_header = next(seq_reader)

        # Chunk accumulators
        chroms, poses, strands = [], [], []
        ref_seqs, alt_seqs, mafs = [], [], []

        pbar = tqdm(desc="Converting rows to Parquet", unit="rows")

        for var_row, seq_row in zip(var_reader, seq_reader):
            if len(var_row) < 7 or len(seq_row) < 5:
                skipped_rows += 1
                continue

            v_chrom = var_row[0].strip()
            s_chrom = seq_row[0].strip()

            # Align check: verify matching chromosome
            if v_chrom != s_chrom:
                skipped_rows += 1
                continue

            try:
                pos = int(seq_row[1])
            except ValueError:
                skipped_rows += 1
                continue

            strand = seq_row[2].strip()
            ref_seq = seq_row[3].strip()
            alt_seq = seq_row[4].strip()
            maf = parse_maf(var_row[6])

            chroms.append(v_chrom)
            poses.append(pos)
            strands.append(strand)
            ref_seqs.append(ref_seq)
            alt_seqs.append(alt_seq)
            mafs.append(maf)

            total_rows += 1
            pbar.update(1)

            if len(chroms) >= chunk_size:
                batch_table = pa.Table.from_arrays([
                    pa.array(chroms, type=pa.string()),
                    pa.array(poses, type=pa.int64()),
                    pa.array(strands, type=pa.string()),
                    pa.array(ref_seqs, type=pa.string()),
                    pa.array(alt_seqs, type=pa.string()),
                    pa.array(mafs, type=pa.float32())
                ], schema=schema)
                writer.write_table(batch_table)
                chroms, poses, strands = [], [], []
                ref_seqs, alt_seqs, mafs = [], [], []

        # Write remaining rows
        if chroms:
            batch_table = pa.Table.from_arrays([
                pa.array(chroms, type=pa.string()),
                pa.array(poses, type=pa.int64()),
                pa.array(strands, type=pa.string()),
                pa.array(ref_seqs, type=pa.string()),
                pa.array(alt_seqs, type=pa.string()),
                pa.array(mafs, type=pa.float32())
            ], schema=schema)
            writer.write_table(batch_table)

        pbar.close()

    writer.close()
    elapsed = time.time() - t0

    parquet_size_gb = output_parquet.stat().st_size / (1024 ** 3)
    print(f"\nConversion finished in {elapsed:.2f} seconds!")
    print(f"Total processed rows: {total_rows:,}")
    print(f"Skipped rows: {skipped_rows:,}")
    print(f"Parquet file size: {parquet_size_gb:.2f} GB")

if __name__ == "__main__":
    convert_to_parquet()
