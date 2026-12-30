import os
import sys
import gzip
import sqlite3
import requests
from pathlib import Path

# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLINVAR_URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"
DB_PATH = PROJECT_ROOT / "data" / "clinvar.db"
TEMP_GZ_PATH = PROJECT_ROOT / "data" / "variant_summary.txt.gz"

def generate_mock_db():
    print("Initializing mock ClinVar database (TESTING/OFFLINE MODE ONLY)...")
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
        
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE clinvar (
            chrom TEXT,
            pos INTEGER,
            ref TEXT,
            alt TEXT,
            gene_symbol TEXT,
            clinical_significance TEXT,
            phenotype_list TEXT
        )
    """)
    
    mock_records = [
        ("11", 5227002, "T", "A", "HBB", "Pathogenic", "Beta Thalassemia / Sickle cell anemia"),
        ("11", 5227005, "C", "G", "HBB", "Pathogenic", "Beta Thalassemia"),
        ("11", 5227010, "G", "A", "HBB", "Likely pathogenic", "Beta Thalassemia"),
        ("X", 31137345, "C", "T", "DMD", "Pathogenic", "Duchenne muscular dystrophy"),
        ("X", 31140000, "G", "A", "DMD", "Pathogenic", "Duchenne muscular dystrophy / Becker muscular dystrophy"),
        ("7", 117480000, "G", "T", "CFTR", "Pathogenic", "Cystic Fibrosis"),
        ("7", 117480100, "A", "G", "CFTR", "Likely pathogenic", "Cystic Fibrosis / Hereditary pancreatitis"),
        ("5", 70925000, "A", "G", "SMN1", "Pathogenic", "Spinal muscular atrophy"),
        ("X", 154835000, "T", "C", "F8", "Pathogenic", "Hemophilia A"),
        ("X", 154536000, "G", "A", "G6PD", "Pathogenic", "G6PD Deficiency / Hemolytic anemia / Neonatal favism"),
        ("17", 7673802, "C", "T", "TP53", "Pathogenic", "Li-Fraumeni syndrome / Hereditary cancer predisposing syndrome"),
        ("17", 43044295, "T", "C", "BRCA1", "Pathogenic", "Hereditary breast and ovarian cancer syndrome"),
        ("13", 32315474, "G", "A", "BRCA2", "Pathogenic", "Hereditary breast and ovarian cancer syndrome"),
        ("10", 87864000, "C", "G", "PTEN", "Pathogenic", "PTEN hamartoma tumor syndrome / Cowden syndrome"),
        ("5", 112837000, "A", "T", "APC", "Pathogenic", "Familial adenomatous polyposis"),
        ("22", 42127500, "G", "A", "CYP2D6", "Pathogenic / Poor Metabolizer", "Poor metabolizer of debrisoquine / Drug response"),
        ("10", 94762800, "C", "T", "CYP2C19", "Pathogenic / Poor Metabolizer", "Poor metabolizer of clopidogrel / Drug response"),
        ("1", 97082300, "G", "A", "DPYD", "Pathogenic / Poor Metabolizer", "Dihydropyrimidine dehydrogenase deficiency / 5-FU toxicity risk"),
    ]
    
    import random
    random.seed(42)
    genes_db = [
        ("HBB", "Beta Thalassemia", "11", 5220000),
        ("CFTR", "Cystic Fibrosis", "7", 117400000),
        ("DMD", "Duchenne muscular dystrophy", "X", 31100000),
        ("SMN1", "Spinal muscular atrophy", "5", 70900000),
        ("F8", "Hemophilia A", "X", 154800000),
        ("G6PD", "G6PD Deficiency", "X", 154500000),
        ("PAH", "Phenylketonuria", "12", 102800000),
        ("GAA", "Pompe disease", "17", 80100000),
        ("LDLR", "Familial hypercholesterolemia", "19", 11100000),
        ("MYBPC3", "Familial hypertrophic cardiomyopathy", "11", 47300000),
    ]
    
    for i in range(12000):
        gene, disease, chrom, base_pos = random.choice(genes_db)
        pos = base_pos + random.randint(1, 100000)
        ref = random.choice(["A", "C", "G", "T"])
        alt = random.choice([x for x in ["A", "C", "G", "T"] if x != ref])
        sig = random.choice(["Pathogenic", "Likely pathogenic", "Uncertain significance", "Benign", "Likely benign"])
        mock_records.append((chrom, pos, ref, alt, gene, sig, disease))
        
    cursor.executemany("INSERT INTO clinvar VALUES (?, ?, ?, ?, ?, ?, ?)", mock_records)
    cursor.execute("CREATE INDEX idx_clinvar_coords ON clinvar (chrom, pos, ref, alt)")
    cursor.execute("CREATE INDEX idx_clinvar_sig ON clinvar (chrom, clinical_significance)")
    conn.commit()
    conn.close()
    print(f"Mock ClinVar database created successfully at {DB_PATH} with {len(mock_records)} records.")

def download_and_parse_clinvar(cleanup_gz: bool = False):
    print(f"Starting ClinVar Full download from NCBI: {CLINVAR_URL}")
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    # 1. Check existing partial or full download
    downloaded = 0
    total_size = 0
    try:
        head_resp = requests.head(CLINVAR_URL, timeout=15)
        total_size = int(head_resp.headers.get('content-length', 0))
    except Exception as e:
        print(f"Warning: Could not fetch HEAD info: {e}")

    headers = {}
    if TEMP_GZ_PATH.exists():
        downloaded = TEMP_GZ_PATH.stat().st_size
        if total_size > 0 and downloaded == total_size:
            print(f"Found fully downloaded {TEMP_GZ_PATH} ({downloaded / (1024*1024):.1f} MB). Skipping download.")
        elif total_size > 0 and downloaded < total_size:
            print(f"Resuming download from byte {downloaded} of {total_size}...")
            headers['Range'] = f"bytes={downloaded}-"
        else:
            downloaded = 0

    if total_size == 0 or downloaded < total_size:
        mode = 'ab' if downloaded > 0 else 'wb'
        response = requests.get(CLINVAR_URL, headers=headers, stream=True, timeout=(10, 60))
        response.raise_for_status()
        
        print(f"Downloading variant_summary.txt.gz ({total_size / (1024*1024):.2f} MB)...")
        with open(TEMP_GZ_PATH, mode) as f:
            for chunk in response.iter_content(chunk_size=1024*1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        sys.stdout.write(f"\rProgress: {downloaded / total_size * 100:.1f}% ({downloaded / (1024*1024):.1f} / {total_size / (1024*1024):.1f} MB)")
                        sys.stdout.flush()
        print("\nDownload completed!")

    # 2. Parse downloaded file and insert into SQLite
    print("Parsing ClinVar summary and building SQLite index database...")
    temp_db_path = DB_PATH.with_suffix(".tmp.db")
    if temp_db_path.exists():
        temp_db_path.unlink()
        
    conn = sqlite3.connect(str(temp_db_path))
    cursor = conn.cursor()
    cursor.execute("PRAGMA synchronous = OFF")
    cursor.execute("PRAGMA journal_mode = MEMORY")
    cursor.execute("""
        CREATE TABLE clinvar (
            chrom TEXT,
            pos INTEGER,
            ref TEXT,
            alt TEXT,
            gene_symbol TEXT,
            clinical_significance TEXT,
            phenotype_list TEXT
        )
    """)
    
    inserted_count = 0
    batch = []
    
    try:
        with gzip.open(TEMP_GZ_PATH, 'rt', encoding='utf-8', errors='replace') as f:
            header_line = f.readline()
            if not header_line:
                raise ValueError("variant_summary file is empty!")
            header = header_line.strip().split('\t')
            col_map = {name: idx for idx, name in enumerate(header)}
            
            assembly_idx = col_map.get("Assembly")
            chrom_idx = col_map.get("Chromosome")
            pos_idx = col_map.get("Start")
            ref_idx = col_map.get("ReferenceAlleleVCF")
            alt_idx = col_map.get("AlternateAlleleVCF")
            sig_idx = col_map.get("ClinicalSignificance")
            gene_idx = col_map.get("GeneSymbol")
            pheno_idx = col_map.get("PhenotypeList")
            
            if None in (assembly_idx, chrom_idx, pos_idx, ref_idx, alt_idx, sig_idx):
                raise ValueError(f"Missing required columns in ClinVar header! Found: {list(col_map.keys())[:10]}")
            
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) <= max(chrom_idx, pos_idx, ref_idx, alt_idx):
                    continue
                    
                # 1. Filter for GRCh38
                if parts[assembly_idx] != "GRCh38":
                    continue
                    
                sig = parts[sig_idx].strip()
                chrom = parts[chrom_idx].strip().upper().replace("CHR", "")
                try:
                    pos = int(parts[pos_idx])
                except ValueError:
                    continue
                    
                ref = parts[ref_idx].strip().upper()
                alt = parts[alt_idx].strip().upper()
                gene = parts[gene_idx].strip() if gene_idx is not None and gene_idx < len(parts) else ""
                pheno = parts[pheno_idx].strip() if pheno_idx is not None and pheno_idx < len(parts) else ""
                
                if not ref or not alt or ref == "-" or alt == "-":
                    continue
                    
                batch.append((chrom, pos, ref, alt, gene, sig, pheno))
                
                if len(batch) >= 20000:
                    cursor.executemany("INSERT INTO clinvar VALUES (?, ?, ?, ?, ?, ?, ?)", batch)
                    inserted_count += len(batch)
                    batch = []
                    sys.stdout.write(f"\rInserted: {inserted_count:,} clinical records...")
                    sys.stdout.flush()
            
            if batch:
                cursor.executemany("INSERT INTO clinvar VALUES (?, ?, ?, ?, ?, ?, ?)", batch)
                inserted_count += len(batch)
                
        print(f"\nParsing completed! Total clinical records inserted: {inserted_count:,}")
        print("Creating index on coordinates (chrom, pos, ref, alt)...")
        cursor.execute("CREATE INDEX idx_clinvar_coords ON clinvar (chrom, pos, ref, alt)")
        cursor.execute("CREATE INDEX idx_clinvar_sig ON clinvar (chrom, clinical_significance)")
        conn.commit()
        conn.close()
        
        # Atomically replace old DB with new one
        if DB_PATH.exists():
            DB_PATH.unlink()
        temp_db_path.rename(DB_PATH)
        print(f"Database successfully created at {DB_PATH}!")
        
        if cleanup_gz and TEMP_GZ_PATH.exists():
            TEMP_GZ_PATH.unlink()
            print("Cleaned up temporary download file.")
    except Exception as e:
        if conn:
            conn.close()
        if temp_db_path.exists():
            temp_db_path.unlink()
        raise e

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--mock":
        generate_mock_db()
    else:
        try:
            download_and_parse_clinvar()
        except Exception as e:
            print(f"\n[ERROR] Failed to download or build ClinVar database: {e}")
            print("You can inspect the error or run with '--mock' if you specifically need an offline test environment.")
            sys.exit(1)
