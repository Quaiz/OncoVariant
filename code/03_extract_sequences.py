#!/usr/bin/env python
"""Extract reference and alternate DNA sequences with flanking regions from filtered variants."""
import os
import csv
from pathlib import Path
from tqdm import tqdm
from pyfaidx import Fasta
from Bio.Seq import Seq

def extract_sequences() -> None:
    """
    Extract sequence windows (±50bp) around variants from Homo_sapiens.GRCh38.dna.primary_assembly.fa,
    handling strand awareness and chromosome bounds correctly.
    """
    # Hardcode paths
    base_dir = Path("D:/ThirdYearsInHell/miniproject/GenExpressionCancerRNA")
    variants_path = base_dir / "processed" / "filtered_variants.csv"
    fasta_path = base_dir / "Homo_sapiens.GRCh38.dna.primary_assembly.fa"
    output_path = base_dir / "processed" / "sequences.csv"
    flank_len = 50

    # Create directories if they don't exist
    os.makedirs(base_dir / "processed", exist_ok=True)

    # Check if input files exist
    if not variants_path.exists():
        raise FileNotFoundError(f"Filtered variants CSV file not found: {variants_path}")
    if not fasta_path.exists():
        raise FileNotFoundError(f"Reference genome file not found: {fasta_path}")

    print("Loading FASTA reference genome index...")
    fasta = Fasta(str(fasta_path))
    print("Genome loaded successfully.")

    # Limit warning messages for missing chromosomes
    missing_chroms = set()

    # Read from filtered_variants.csv and write to sequences.csv using csv module
    with open(variants_path, 'r', newline='') as infile:
        reader = csv.reader(infile)
        
        # Read header: chrom,start,end,strand,ref,alt,attributes
        header = next(reader)
        
        with open(output_path, 'w', newline='') as outfile:
            writer = csv.writer(outfile)
            writer.writerow(['chrom', 'pos', 'strand', 'ref_seq', 'alt_seq'])

            # Wrap reader in tqdm for progress tracking
            for row in tqdm(reader, desc="Extracting sequences"):
                if len(row) < 6:
                    continue
                chrom = row[0].strip()
                try:
                    start = int(row[1])
                    end = int(row[2])
                except ValueError:
                    continue
                strand = row[3].strip()
                ref = row[4].strip()
                alt = row[5].strip()

                # Use midpoint for pos output compatibility
                pos = start + (end - start) // 2 if end > start else start

                # Extract sequences from FASTA
                try:
                    chrom_seq = fasta[chrom]
                    chrom_len = len(chrom_seq)
                except KeyError:
                    if chrom not in missing_chroms:
                        print(f"\nWarning: Chromosome {chrom} not found in FASTA, skipping.")
                        missing_chroms.add(chrom)
                    continue

                # 1. Left Flanking Sequence (start - flank_len to start)
                left_start = max(0, start - flank_len)
                left_flank = str(chrom_seq[left_start:start])
                if len(left_flank) < flank_len:
                    left_flank = 'N' * (flank_len - len(left_flank)) + left_flank

                # 2. Right Flanking Sequence (end + 1 to end + 1 + flank_len)
                right_end = min(chrom_len, end + 1 + flank_len)
                right_flank = str(chrom_seq[end + 1:right_end])
                if len(right_flank) < flank_len:
                    right_flank = right_flank + 'N' * (flank_len - len(right_flank))

                # 3. Assemble full reference and alternate sequences
                ref_seq = left_flank + ref + right_flank
                alt_seq = left_flank + alt + right_flank

                # 4. Handle negative strand reverse complementation
                if strand == '-':
                    ref_seq = str(Seq(ref_seq).reverse_complement())
                    alt_seq = str(Seq(alt_seq).reverse_complement())

                # Write record
                writer.writerow([chrom, pos, strand, ref_seq, alt_seq])

    print(f"Saved sequences to {output_path}")

if __name__ == "__main__":
    extract_sequences()