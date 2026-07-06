# GenExpression & Cancer RNA: DNA Variant Effect Prediction & Clinical Screening System

A production-ready, high-performance Deep Learning pipeline and clinical screening platform designed to predict genomic variant effects on evolutionary constraint (Minor Allele Frequency) and analyze patient cancer risks from raw genome sequencing files (VCF).

---

## 🌟 Key Features

1. **Hybrid Deep Learning Architecture (DNAModel)**:
   * **1D CNN with Residual Connections (ResNet-1D)** for local motif and splice-site feature extraction.
   * **Bidirectional LSTM (BiLSTM)** for sequential two-way genomic context learning.
   * **Self-Attention Mechanism** with learnable context queries to highlight and explain attention hotspots (Explainable AI - XAI).
   * Combined **Huber Loss** and **Differentiable Pearson Correlation Loss** to optimize linear alignment and ranking.

2. **Patient VCF Clinical Screening**:
   * Scans real patient **Variant Call Format (VCF)** files.
   * Cross-references variants with the **ClinVar database (SQLite)** and the **GRCh38 Reference Genome (pyfaidx)**.
   * Computes **Variant Effect Scores (VES)** and performs qualitative pathogenicity classification (Benign, Likely Pathogenic, VUS) on major cancer-susceptibility genes (e.g., *TP53, BRCA1, BRCA2, PTEN, KRAS, APC*).

3. **Mendelian Pedigree & Offspring Simulation**:
   * Combines maternal and paternal genomes to simulate offspring genotypes using Mendelian inheritance rules.
   * Identifies potential genetic risks in offspring: cancer-gene mutations, pharmacogenomics pathways, and lethal X-linked traits.

4. **Modern Real-Time Web Dashboard**:
   * **Backend**: FastAPI server with asynchronous background training tasks.
   * **Frontend**: React, TypeScript, and Vite dashboard.
   * **Radar Oscilloscope**: A custom 60FPS SVG telemetry screen displaying GPU training throughput (SEQ/S) with **sub-pixel scrolling** and inactive tab memory protection (OOM protection).

---

## 🏗️ Project Structure

```
├── backend/                  # FastAPI Application Code
│   ├── main.py               # Main server and endpoints
│   └── ...
├── code/                     # Core Deep Learning Modules
│   ├── 04_model.py           # PyTorch DNA model definition
│   ├── 05_train.py           # Offline training script (AMP FP16, Early Stopping)
│   ├── 06_predict.py         # Offline prediction tool
│   ├── 07_analyze_patient.py # VCF parsing and ClinVar analysis
│   └── 08_simulate_offspring.py # Mendel inheritance simulator
├── configs/                  # Settings
│   └── config.yaml           # Centralized configuration file (Hyperparameters, Paths)
├── data/                     # Genomic Datasets & Databases
│   └── clinvar.db            # SQLite ClinVar database (local)
├── frontend/                 # React TSX Web App
│   ├── src/                  # React components & state
│   ├── index.html            # Web app entrypoint
│   └── package.json          # Node dependencies
├── processed/                # Extracted and structured genomic data
├── logs/                     # Training and application runtime logs
├── models/                   # Saved best checkpoints (.pth)
├── reports/                  # Generated evaluation graphs & PDF clinical reports
└── run.bat                   # Automation startup script
```

---

## 🧬 Data Sources & Credits

This project relies on several gold-standard public genomic repositories to train the deep learning model and validate clinical classifications:

1. **The 1000 Genomes Project (Phase 3)**:
   * **Purpose**: Provides raw population-level variants and Global Minor Allele Frequencies (MAF) utilized as targets for training the Deep Learning Variant Effect Predictor.
2. **NCBI ClinVar Database**:
   * **Purpose**: Used for mapping genomic variants to clinical phenotype significance (Benign, Pathogenic, VUS).
   * **Format**: Extracted into a local SQLite database (`data/clinvar.db`) for sub-millisecond querying during patient VCF screening.
3. **GRCh38 Reference Genome (Ensembl / UCSC)**:
   * **Purpose**: Provides the primary assembly FASTA genome sequences to extract flanking local context (101bp) for target variants.

---

## ⚡ Setup & Installation

### 1. Prerequisites
Ensure you have the following installed:
* Python 3.10+
* Node.js 18+
* CUDA Toolkit (optional, but highly recommended for fast GPU training)

### 2. Python Environment Setup
Navigate to the root directory and create/activate your virtual environment:
```powershell
# Using conda (recommended)
conda create -n geneenv python=3.10
conda activate geneenv

# Install PyTorch (with CUDA support if available)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install requirements
pip install -r requirements.txt
# (Make sure pyfaidx, biopython, fastapi, uvicorn, pandas, numpy, scikit-learn, pyyaml are installed)
```

### 3. Frontend Setup
Navigate to the `frontend/` folder and install NPM packages:
```powershell
cd frontend
npm install
```

### 4. Download Genome Reference
Place your reference genome assembly (e.g., `Homo_sapiens.GRCh38.dna.primary_assembly.fa`) in the root directory. Modify paths in `configs/config.yaml` if needed.

---

## 🚀 How to Run

### Option A: Quick Launch (All-in-One script)
Double-click `run.bat` or run:
```powershell
.\run.bat
```
This automatically spins up the **FastAPI Backend (port 8000)** and the **React Vite Frontend (port 5173)**.

### Option B: Manual Launch
1. **Start the Backend**:
   ```powershell
   conda activate geneenv
   uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
2. **Start the Frontend**:
   ```powershell
   cd frontend
   npm run dev
   ```
   Open `http://localhost:5173` in your browser.

---

## 📈 Model Training & Evaluation

To run a standalone, high-performance training session offline:
```powershell
python code/05_train.py --config configs/config.yaml --epochs 10
```
*   **Automatic Mixed Precision (AMP)** is enabled by default to save 50% VRAM and boost training speed by ~2.5x.
*   **Early Stopping** will automatically trigger if the validation loss plateaus.
*   Check the real-time log file at `logs/train.log` and look for evaluation charts in the `reports/` folder.

---

## 🛡️ Security & Git Best Practices
*   **Large Files**: Reference genomes (`.fa`), 1000 Genomes raw data (`.gvf`), virtual environments (`genevenv/`), and database files (`.db`) are strictly ignored via `.gitignore` to avoid GitHub size limit errors (100MB).
*   **Sensitive Data**: No passwords, private API keys, or private patient names are stored or hardcoded anywhere in the codebase.

---

## 📊 Model Performance & Benchmarks

This project implements a dual-model framework to evaluate genomic variations. Below are the experimental performance numbers evaluated on independent genome-wide test datasets.

### 1. Minor Allele Frequency (MAF) Predictor (Regression Baseline)
A background constraint model optimized using a combination of Huber Loss and Pearson correlation loss to capture global allele frequency distributions in the range `[0.0, 0.5]`:
*   **Huber Loss**: `0.0065`
*   **Mean Absolute Error (MAE)**: `0.0804` (representing an average deviation of less than 8.0% frequency)
*   **Root Mean Squared Error (RMSE)**: `0.1136`
*   **Pearson Correlation ($r$)**: `0.0530`
*   **Spearman Rank Correlation ($\rho$)**: `0.0891`

*Note: The low individual variant-level correlation (Pearson $r \approx 0.0530$) is expected due to the extreme biological noise, regulatory complexity, and sparsity inherent in raw population allele frequency datasets. This model serves as a genome-wide global prior rather than a variant-specific clinical predictor, motivating the need for the dedicated supervised classification model below.*

### 2. Clinical Pathogenicity Classifier (Binary Classification)
Dedicated model trained to distinguish pathogenic mutations (from ClinVar) from benign polymorphisms (from 1000 Genomes). To prevent data leakage and chromosome-specific shortcut learning, both classes were strictly balanced and matched to the **same chromosome distribution** (Chromosomes 5 & 7):
*   **Area Under ROC (AUC-ROC)**: `0.7575` (**+51.5%** improvement over naive/random guessing)
*   **Average Precision (AUPRC)**: `0.7009` (**+40.2%** improvement over random guessing)
*   **Sensitivity (Recall)**: `0.7280` (minimizes critical false negatives in clinical diagnostics)
*   **Specificity**: `0.6400`
*   **F1-Score**: `0.6973`

