import os
import sys
import gzip
import sqlite3
import requests
from pathlib import Path

# NCBI ClinVar summary URL
CLINVAR_URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"
DB_PATH = Path("data/clinvar.db")
TEMP_GZ_PATH = Path("data/variant_summary.txt.gz")

def generate_mock_db():
    print("Initializing mock ClinVar database...")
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
    
    # We will generate a broad set of clinical variants for testing
    mock_records = [
        # Thalassemia (HBB - Chr 11) - Autosomal Recessive
        ("11", 5227002, "T", "A", "HBB", "Pathogenic", "Beta Thalassemia / Sickle cell anemia"),
        ("11", 5227005, "C", "G", "HBB", "Pathogenic", "Beta Thalassemia"),
        ("11", 5227010, "G", "A", "HBB", "Likely Pathogenic", "Beta Thalassemia"),
        
        # Loạn dưỡng cơ Duchenne (DMD - Chr X) - X-linked Recessive
        ("X", 31137345, "C", "T", "DMD", "Pathogenic", "Duchenne muscular dystrophy"),
        ("X", 31140000, "G", "A", "DMD", "Pathogenic", "Duchenne muscular dystrophy / Becker muscular dystrophy"),
        
        # Xơ nang (CFTR - Chr 7) - Autosomal Recessive
        ("7", 117480000, "G", "T", "CFTR", "Pathogenic", "Cystic Fibrosis"),
        ("7", 117480100, "A", "G", "CFTR", "Likely Pathogenic", "Cystic Fibrosis / Hereditary pancreatitis"),
        
        # Teo cơ tủy (SMN1 - Chr 5) - Autosomal Recessive
        ("5", 70925000, "A", "G", "SMN1", "Pathogenic", "Spinal muscular atrophy"),
        
        # Máu khó đông (F8 - Chr X) - X-linked Recessive
        ("X", 154835000, "T", "C", "F8", "Pathogenic", "Hemophilia A"),
        
        # G6PD Deficiency (G6PD - Chr X) - X-linked Lethal/Susceptibility
        ("X", 154536000, "G", "A", "G6PD", "Pathogenic", "G6PD Deficiency / Hemolytic anemia / Neonatal favism"),
        
        # Cancer Genes (Pathogenic clinical cases)
        ("17", 7673802, "C", "T", "TP53", "Pathogenic", "Li-Fraumeni syndrome / Hereditary cancer predisposing syndrome"),
        ("17", 43044295, "T", "C", "BRCA1", "Pathogenic", "Hereditary breast and ovarian cancer syndrome"),
        ("13", 32315474, "G", "A", "BRCA2", "Pathogenic", "Hereditary breast and ovarian cancer syndrome"),
        ("10", 87864000, "C", "G", "PTEN", "Pathogenic", "PTEN hamartoma tumor syndrome / Cowden syndrome"),
        ("5", 112837000, "A", "T", "APC", "Pathogenic", "Familial adenomatous polyposis"),
        
        # Pharmacogenomics cases
        ("22", 42127500, "G", "A", "CYP2D6", "Pathogenic / Poor Metabolizer", "Poor metabolizer of debrisoquine / Drug response"),
        ("10", 94762800, "C", "T", "CYP2C19", "Pathogenic / Poor Metabolizer", "Poor metabolizer of clopidogrel / Drug response"),
        ("1", 97082300, "G", "A", "DPYD", "Pathogenic / Poor Metabolizer", "Dihydropyrimidine dehydrogenase deficiency / 5-FU toxicity risk"),
    ]
    
    # Let's populate 10,000 mock records to simulate a rich ClinVar environment
    # We will randomly scatter variants on chromosomes 1 to 22 and X for different genes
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
        sig = random.choice(["Pathogenic", "Likely Pathogenic", "Uncertain significance", "Risk factor"])
        mock_records.append((chrom, pos, ref, alt, gene, sig, disease))
        
    cursor.executemany("INSERT INTO clinvar VALUES (?, ?, ?, ?, ?, ?, ?)", mock_records)
    
    cursor.execute("CREATE INDEX idx_clinvar_coords ON clinvar (chrom, pos, ref, alt)")
    conn.commit()
    conn.close()
    print(f"Mock ClinVar database created successfully at {DB_PATH} with {len(mock_records)} records.")

def download_and_parse_clinvar():
    print(f"Starting ClinVar Full download from NCBI: {CLINVAR_URL}")
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    # 1. Download file with progress report
    try:
        response = requests.get(CLINVAR_URL, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        print(f"Downloading variant_summary.txt.gz ({total_size / (1024*1024):.2f} MB)...")
        with open(TEMP_GZ_PATH, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1024*1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        sys.stdout.write(f"\rProgress: {downloaded / total_size * 100:.1f}% ({downloaded / (1024*1024):.1f} MB)")
                        sys.stdout.flush()
        print("\nDownload completed!")
    except Exception as e:
        print(f"\nDownload failed: {e}")
        print("Falling back to generating a rich local mock ClinVar database...")
        generate_mock_db()
        return

    # 2. Parse downloaded file and insert into SQLite
    print("Parsing ClinVar summary and building SQLite index database...")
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
    
    inserted_count = 0
    batch = []
    
    try:
        with gzip.open(TEMP_GZ_PATH, 'rt', encoding='utf-8') as f:
            header = f.readline().strip().split('\t')
            
            # Map column names to indices
            col_map = {name: idx for idx, name in enumerate(header)}
            
            # Key columns we need
            assembly_idx = col_map.get("Assembly")
            chrom_idx = col_map.get("Chromosome")
            pos_idx = col_map.get("Start")
            ref_idx = col_map.get("ReferenceAlleleVCF")
            alt_idx = col_map.get("AlternateAlleleVCF")
            sig_idx = col_map.get("ClinicalSignificance")
            gene_idx = col_map.get("GeneSymbol")
            pheno_idx = col_map.get("PhenotypeList")
            
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) <= max(chrom_idx, pos_idx, ref_idx, alt_idx):
                    continue
                    
                # 1. Filter for GRCh38
                if parts[assembly_idx] != "GRCh38":
                    continue
                    
                sig = parts[sig_idx]
                # 2. Filter out Benign/Likely Benign
                if "Benign" in sig or "benign" in sig:
                    continue
                    
                chrom = parts[chrom_idx].upper().replace("CHR", "")
                try:
                    pos = int(parts[pos_idx])
                except ValueError:
                    continue
                    
                ref = parts[ref_idx]
                alt = parts[alt_idx]
                gene = parts[gene_idx]
                pheno = parts[pheno_idx]
                
                # We skip missing coords or multi-nucleotide deletions/insertions if they are empty
                if not ref or not alt or ref == "-" or alt == "-":
                    continue
                    
                batch.append((chrom, pos, ref, alt, gene, sig, pheno))
                
                if len(batch) >= 10000:
                    cursor.executemany("INSERT INTO clinvar VALUES (?, ?, ?, ?, ?, ?, ?)", batch)
                    inserted_count += len(batch)
                    batch = []
                    sys.stdout.write(f"\rInserted: {inserted_count} clinical records...")
                    sys.stdout.flush()
            
            if batch:
                cursor.executemany("INSERT INTO clinvar VALUES (?, ?, ?, ?, ?, ?, ?)", batch)
                inserted_count += len(batch)
                
        print(f"\nParsing completed! Total clinical records inserted: {inserted_count}")
        print("Creating index on coordinates (chrom, pos, ref, alt)...")
        cursor.execute("CREATE INDEX idx_clinvar_coords ON clinvar (chrom, pos, ref, alt)")
        conn.commit()
        print("Database index successfully optimized!")
    except Exception as e:
        print(f"\nParsing failed: {e}")
        print("Falling back to generating a rich local mock ClinVar database...")
        conn.close()
        generate_mock_db()
        return
    finally:
        if conn:
            conn.close()
        # Clean up large downloaded file to save disk space
        if TEMP_GZ_PATH.exists():
            TEMP_GZ_PATH.unlink()
            print("Cleaned up temporary download file to save space.")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--mock":
        generate_mock_db()
    else:
        # Download and parse
        download_and_parse_clinvar()
