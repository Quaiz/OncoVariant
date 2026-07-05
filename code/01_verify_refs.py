#!/usr/bin/env python
"""Extract variant information from GVF file with streaming and direct CSV writing."""
import os
import json
from pathlib import Path
import csv
from tqdm import tqdm

def verify_refs() -> None:
    """
    Read GVF file line-by-line, parse variants, apply filters, and save to CSV.
    Save chromosome map to JSON.

    Raises:
        FileNotFoundError: If GVF file is missing.
    """
    # Hardcode paths
    base_dir = Path("D:/ThirdYearsInHell/miniproject/GenExpressionCancerRNA")
    gvf_path = base_dir / "1000GENOMES-phase_3.gvf"  # Changed to .gvf
    output_path = base_dir / "processed" / "variants.csv"
    chr_map_path = base_dir / "processed" / "chr_name_map.json"

    # Create directories if they don't exist
    os.makedirs(base_dir / "processed", exist_ok=True)

    # Check if GVF file exists
    if not gvf_path.exists():
        raise FileNotFoundError(f"GVF file not found: {gvf_path}")

    # Initialize chromosome map
    chr_map = {}

    # Write CSV header and stream variants
    with open(output_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['chrom', 'start', 'end', 'strand', 'ref', 'alt', 'attributes'])

        # Parse GVF file with streaming
        with open(gvf_path, 'r') as f:
            for line in tqdm(f, desc="Parsing GVF"):
                if line.startswith('#'):
                    if line.startswith('##sequence-region'):
                        chrom = line.strip().split()[1]
                        chr_map[chrom] = chrom
                    continue
                fields = line.strip().split('\t')
                if len(fields) != 9:
                    continue

                # Extract fields
                chrom = fields[0]
                start = int(fields[3]) - 1  # Convert to 0-based
                end = int(fields[4]) - 1    # Convert to 0-based
                strand = fields[6]
                attributes = fields[8]

                # Parse ref and alt from attributes
                ref = ''
                alt = ''
                for attr in attributes.split(';'):
                    if attr.startswith('Reference_seq='):
                        ref = attr.split('=')[1]
                    elif attr.startswith('Variant_seq='):
                        alt = attr.split('=')[1]
                if not ref or not alt:
                    continue

                # Apply filters
                if (len(ref) > 50 or len(alt) > 50 or
                    fields[2] not in ["SNP", "SNV", "INDEL"]):
                    continue

                # Write to CSV
                writer.writerow([chrom, start, end, strand, ref, alt, attributes])

    # Save chromosome map
    with open(chr_map_path, 'w') as f:
        json.dump(chr_map, f, indent=2)
    print(f"Saved variants to {output_path}")
    print(f"Saved chromosome map to {chr_map_path}")

verify_refs()