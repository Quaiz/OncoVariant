#!/usr/bin/env python
"""Parse and filter variants from variants.csv using fast streaming."""
import os
import csv
from pathlib import Path
from tqdm import tqdm

def parse_gvf() -> None:
    """
    Read variants.csv using csv module, split multi-allelic variants,
    apply filters, and save to filtered_variants.csv.
    """
    # Hardcode paths
    base_dir = Path("D:/ThirdYearsInHell/miniproject/GenExpressionCancerRNA")
    input_path = base_dir / "processed" / "variants.csv"
    output_path = base_dir / "processed" / "filtered_variants.csv"

    # Create directories if they don't exist
    os.makedirs(base_dir / "processed", exist_ok=True)

    # Check if input file exists
    if not input_path.exists():
        raise FileNotFoundError(f"Variants CSV file not found: {input_path}")

    # Define filters
    valid_chromosomes = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "X", "Y"}
    max_length = 50

    print("Filtering variants...")
    
    # We already counted the total lines in variants.csv as 37711939
    total_lines = 37711939

    with open(input_path, 'r', newline='') as infile:
        reader = csv.reader(infile)
        
        # Read header
        header = next(reader)
        
        with open(output_path, 'w', newline='') as outfile:
            writer = csv.writer(outfile)
            writer.writerow(header)
            
            # Use tqdm with manual total to avoid scanning the file twice
            for row in tqdm(reader, total=total_lines - 1, desc="Filtering variants"):
                if len(row) < 7:
                    continue
                chrom = row[0].strip()
                start = row[1]
                end = row[2]
                strand = row[3]
                ref = row[4].strip()
                alt_raw = row[5].strip()
                attributes = row[6]

                # Type mismatch fix: check chrom string representation
                if chrom not in valid_chromosomes:
                    continue

                if len(ref) > max_length:
                    continue

                # Split multi-allelic alt alleles (e.g., "G,T" -> "G" and "T")
                alt_alleles = [a.strip() for a in alt_raw.split(',') if a.strip()]
                for alt in alt_alleles:
                    if len(alt) > max_length:
                        continue
                    writer.writerow([chrom, start, end, strand, ref, alt, attributes])

    print(f"Saved filtered variants to {output_path}")

if __name__ == "__main__":
    parse_gvf()