# OncoVariant — DNA Variant Pathogenicity Platform

A production-ready Deep Learning pipeline and clinical genomic screening platform designed to predict DNA variant pathogenicity from raw GRCh38 nucleotide sequences, quantify evolutionary constraint via multi-species foundation models, and perform hereditary cancer and Mendelian offspring risk analysis from patient sequencing files (VCF).

---

## Key Features

1. **Siamese DNA Foundation Model (OncoVariant v2.0)**:
   * **Pretrained Backbone**: `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species` (12-layer ESM Transformer, $`H = 512`$, 6-mer tokenization, pretrained across 850+ species).
   * **Parameter-Efficient Fine-Tuning (PEFT)**: LoRA adapters ($`r = 8, \alpha = 16`$) attached to attention projections ($`W_Q, W_K, W_V`$), updating only **1.48% of parameters (841K / 56.7M)** inside **1.98 GB peak VRAM** on an RTX 3050 4GB GPU.
   * **Siamese Differential Fusion**: Evaluates Indel-safe **510 bp GRCh38 centered Ref/Alt windows**, fusing differential embeddings with a frozen multi-species **Evolutionary Log-Likelihood Ratio (LLR)** shift.
   * **Explainable AI (XAI)**: Extracts last-layer Transformer Attention Hotspot profiles ($`\Delta A`$) with an interactive **6-mer DNA Sequence Track** highlighting mutation-disrupted flanking motifs.
   * **Ablation Baseline**: Includes the legacy v1 `ResNet-1D + BiLSTM + Self-Attention` (101 bp) model for controlled comparison.

2. **Patient VCF Clinical Screening**:
   * Parses real patient **Variant Call Format (VCF)** files (5 built-in clinical profiles plus external `.vcf` upload).
   * Cross-references variants against the **NCBI ClinVar SQLite database (4.62M records)** and **GRCh38 Reference Genome (`pyfaidx`)**.
   * Provides AI Pathogenicity Probability, Evolutionary LLR, adjustable screening threshold, side-by-side profile comparison, and 1-click **Print-Ready Clinical PDF Reports**.

3. **Mix-and-Match Mendelian & Pharmacogenomics (PGx) Offspring Simulation**:
   * Supports arbitrary Father x Mother pairings (16 built-in combinations plus custom parental `.vcf` uploads) via Monte Carlo embryo simulation.
   * Screens oncogenic locus burden, recessive hereditary disorders (`HBB`, `CFTR`), lethal X-linked traits (`G6PD`), and pharmacogenomic drug-metabolism phenotypes (`CYP2D6`, `CYP2C19`, `DPYD`).

4. **Real-Time Web Dashboard**:
   * **Backend**: FastAPI server with thread-safe asynchronous GPU training and real `nvidia-smi` / `torch.cuda` / `psutil` hardware telemetry.
   * **Frontend**: Modular React + TypeScript + Vite dashboard with live throughput telemetry, 300 DPI PNG benchmark export, and clinical PDF report generation.

---

## Mathematical Formulation

### 1. Centered Sequence Windowing and 6-mer Tokenization

Given a genomic variant $`(c, p, \text{ref}, \text{alt})`$ on chromosome $`c`$ at 1-based position $`p`$ with gene strand $`s \in \{+, -\}`$, two fixed-length sequences of length $`W = 510\text{ bp}`$ centered on the variant locus are extracted from the GRCh38 reference assembly (reverse-complemented if $`s = -`$):

```math
S_{\text{ref}}, S_{\text{alt}} \in \{\text{A}, \text{C}, \text{G}, \text{T}, \text{N}\}^{510}
```

Each sequence is tokenized into non-overlapping 6-mer tokens with a leading `[CLS]` token ($`L \approx W / 6 + 1 = 86`$ tokens), producing token ID sequences $`\mathbf{x}_{\text{ref}}, \mathbf{x}_{\text{alt}}`$ and attention masks $`\mathbf{m}_{\text{ref}}, \mathbf{m}_{\text{alt}}`$.

### 2. Low-Rank Adaptation (LoRA)

For each frozen attention projection matrix $`W_0 \in \mathbb{R}^{d \times k}`$ in $`\{W_Q, W_K, W_V\}`$ of the pretrained ESM backbone, LoRA injects a trainable low-rank residual update:

```math
W' = W_0 + \frac{\alpha}{r} B A, \qquad A \in \mathbb{R}^{r \times k}, \quad B \in \mathbb{R}^{d \times r}
```

with rank $`r = 8`$, scaling factor $`\alpha = 16`$, and dropout $`0.1`$. Only $`A`$, $`B`$, and the classification head parameters are updated during training.

### 3. Siamese Center-Window and Global Pooling

Let $`\mathbf{H}(S) = [\mathbf{h}_0, \mathbf{h}_1, \dots, \mathbf{h}_{L-1}] \in \mathbb{R}^{L \times H}`$ ($`H = 512`$) denote the final hidden states of the adapted Transformer backbone for sequence $`S \in \{S_{\text{ref}}, S_{\text{alt}}\}`$. Let $`c_0 = \lfloor L / 2 \rfloor`$ be the mutation-centered token index and $`C = \{c_0 - 2, c_0 - 1, c_0, c_0 + 1, c_0 + 2\}`$ be the 5-token local window around the mutation:

```math
\mathbf{e}_{\text{center}}(S) = \frac{1}{|C|} \sum_{t \in C} \mathbf{h}_t(S) \in \mathbb{R}^{H}
```

```math
\mathbf{e}_{\text{global}}(S) = \frac{\sum_{t=1}^{L-1} m_t \mathbf{h}_t(S)}{\max\left(1, \sum_{t=1}^{L-1} m_t\right)} \in \mathbb{R}^{H}
```

where index $`t = 0`$ (`[CLS]`) is excluded from masked global pooling.

### 4. Evolutionary Log-Likelihood Ratio (LLR) Shift

Using the frozen pretrained multi-species masked language model head $`g_{\text{LM}}: \mathbb{R}^{H} \to \mathbb{R}^{V}`$, the mean token log-probability over the central window $`C`$ estimates evolutionary sequence fitness:

```math
\text{LL}(S) = \frac{1}{|C|} \sum_{t \in C} \log \mathrm{softmax}\left(g_{\text{LM}}(\mathbf{h}_t(S))\right)_{x_t}
```

The normalized evolutionary Log-Likelihood Ratio shift is defined as:

```math
\Delta\text{LLR} = \frac{\mathrm{clip}\left(\text{LL}(S_{\text{alt}}) - \text{LL}(S_{\text{ref}}),\; -10,\; 10\right)}{5}
```

A negative $`\Delta\text{LLR}`$ indicates that the alternate allele is evolutionarily disfavored relative to the reference allele across conserved multi-species genomes.

### 5. Semantic and Geometric Shift Features

From the paired center embeddings $`\mathbf{e}_{\text{ref},c} = \mathbf{e}_{\text{center}}(S_{\text{ref}})`$ and $`\mathbf{e}_{\text{alt},c} = \mathbf{e}_{\text{center}}(S_{\text{alt}})`$, the model computes cosine semantic shift and normalized $`L_2`$ displacement:

```math
\delta_c = \mathbf{e}_{\text{alt},c} - \mathbf{e}_{\text{ref},c}, \qquad \delta_g = \mathbf{e}_{\text{global}}(S_{\text{alt}}) - \mathbf{e}_{\text{global}}(S_{\text{ref}})
```

```math
d_{\text{sem}} = 1 - \frac{\mathbf{e}_{\text{ref},c} \cdot \mathbf{e}_{\text{alt},c}}{\|\mathbf{e}_{\text{ref},c}\|_2 \, \|\mathbf{e}_{\text{alt},c}\|_2}, \qquad d_{L2} = \frac{\|\delta_c\|_2}{\sqrt{H}}
```

### 6. Differential Feature Fusion and Pathogenicity Classification

All sequence-level and biological scalar signals are concatenated with the binary Indel indicator $`I_{\text{indel}} = \mathbb{I}(|\text{ref}| \neq |\text{alt}|)`$ into a joint feature vector $`\mathbf{z} \in \mathbb{R}^{4H + 4}`$ ($`2052`$ dimensions):

```math
\mathbf{z} = \left[\,\mathbf{e}_{\text{alt},c} \;\|\; \delta_c \;\|\; |\delta_c| \;\|\; \delta_g \;\|\; d_{\text{sem}} \;\|\; d_{L2} \;\|\; \Delta\text{LLR} \;\|\; I_{\text{indel}}\,\right]
```

The classification head (LayerNorm -> Linear 256 -> GELU -> Dropout -> Linear 64 -> GELU -> Dropout -> Linear 1) outputs logit $`\ell = f_{\theta}(\mathbf{z})`$ and predicted pathogenicity probability:

```math
\hat{p} = \sigma(\ell) = \frac{1}{1 + e^{-\ell}} \in (0, 1)
```

### 7. Training Objective and Evaluation Metrics

The network is trained with Binary Cross-Entropy with Logits Loss and AdamW weight decay ($`\lambda = 0.01`$):

```math
\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^{N} \left[\, y_i \log \sigma(\ell_i) + (1 - y_i) \log\left(1 - \sigma(\ell_i)\right) \,\right]
```

Clinical classification performance at decision threshold $`\tau`$ (default $`\tau = 0.50`$, configurable in the clinical UI) is evaluated via:

```math
\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Sensitivity (Recall)} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad \text{Specificity} = \frac{\text{TN}}{\text{TN} + \text{FP}}
```

```math
\text{F1} = \frac{2 \cdot \text{Precision} \cdot \text{Sensitivity}}{\text{Precision} + \text{Sensitivity}}, \qquad \text{AUC-ROC} = \int_{0}^{1} \text{TPR}(\text{FPR})\, d(\text{FPR}), \qquad \text{AUPRC} = \int_{0}^{1} \text{Precision}(r)\, dr
```

### 8. Explainable AI (XAI) Attention Hotspot Attribution

Let $`\alpha^{(h)}_{q,j}(S)`$ denote the last-layer attention weight from query token $`q`$ to key token $`j \in \{1, \dots, L-1\}`$ in attention head $`h \in \{1, \dots, N_h\}`$. The token-level importance received by 6-mer bin $`j`$ and its mutation-induced shift are computed as:

```math
A_j(S) = \frac{1}{N_h L} \sum_{h=1}^{N_h} \sum_{q=1}^{L} \alpha^{(h)}_{q,j}(S), \qquad \Delta A_j = \left| A_j(S_{\text{alt}}) - A_j(S_{\text{ref}}) \right|
```

The normalized XAI hotspot score rendered across the 25 central 6-mer bins ($`[-72\text{ bp}, +72\text{ bp}]`$) is:

```math
\tilde{I}_j = \frac{0.5\, A_j(S_{\text{alt}}) + 0.5\, \Delta A_j}{\max_{k} \left(0.5\, A_k(S_{\text{alt}}) + 0.5\, \Delta A_k\right)} \in [0, 1]
```

### 9. Mendelian Offspring Monte Carlo Risk Burden

For $`N_{\text{sim}}`$ simulated embryos, each embryo $`e`$ inherits one allele uniformly at random from each parent at autosomal loci, and $`(X_m)`$ for XY males or $`(X_f, X_m)`$ for XX females at X-linked loci. Confirmed ClinVar Benign variants receive effective risk weight $`w_v = 0`$, confirmed ClinVar Pathogenic variants receive $`w_v = \max(\hat{p}_v, 0.85)`$, and unannotated/VUS variants receive $`w_v = \hat{p}_v`$. Across $`N_{\text{viable}}`$ viable embryos, the mean AI cancer risk burden for gene $`g`$ and total oncogenic burden are:

```math
\bar{R}_g = \frac{1}{N_{\text{viable}}} \sum_{e=1}^{N_{\text{viable}}} \sum_{v \in \mathcal{V}_{e,g}} w_v, \qquad \bar{R}_{\text{total}} = \sum_{g \in \mathcal{G}_{\text{cancer}}} \bar{R}_g
```

---

## Project Structure

```text
├── backend/
│   └── main.py                         # FastAPI server, async training, telemetry, clinical & Mendel APIs
├── code/
│   ├── config.py                       # Dynamic path & YAML configuration loader
│   ├── dataset.py                      # One-hot sequence encoder & dataset utilities
│   ├── genomics_utils.py               # Centralized gene panels, VCF parser, Indel-safe window extractor
│   ├── nt_model.py                     # OncoVariant v2.0 Siamese NT-v2-50M + LoRA + LLR + XAI model
│   ├── train_nt_classifier.py          # Zero-leakage chromosome-split ClinVar training & evaluation
│   ├── 04_model.py                     # Legacy v1 ResNet-1D + BiLSTM + Self-Attention architecture
│   └── generate_report_plots.py        # 300 DPI multi-panel PNG benchmark generator
├── configs/
│   └── config.yaml                     # Centralized hyperparameters and relative file paths
├── data/
│   ├── clinvar.db                      # Local SQLite ClinVar database (4.62M records, gitignored)
│   ├── patient_01..05_*.vcf            # 5 GRCh38-verified clinical patient profiles
│   ├── father_01..04_*.vcf             # 4 mix-and-match paternal genotype profiles
│   └── mother_01..04_*.vcf             # 4 mix-and-match maternal genotype profiles
├── frontend/
│   └── src/
│       ├── App.tsx                     # Root application state & navigation shell
│       ├── components/
│       │   ├── DashboardTab.tsx        # System overview, pipeline flow, Chr 21-22 benchmark card
│       │   ├── TrainingLabTab.tsx      # Interactive GPU training lab, live charts & ablation plots
│       │   ├── PatientTab.tsx          # Clinical diagnostics, XAI 6-mer DNA track, patient comparison
│       │   ├── OffspringTab.tsx        # Mix-and-match Mendelian & PGx screening, couple comparison
│       │   └── TelemetryWidgets.tsx    # Real CUDA/CPU telemetry, EKG throughput oscilloscope, topology map
│       └── utils/
│           └── clinicalReportExport.ts # Print-ready clinical PDF report generator
├── scripts/
│   └── pipeline_and_baseline/          # Legacy ETL scripts, 1000 Genomes converters, v1 training scripts
├── tests/
│   └── test_core.py                    # Core unit tests (VCF parsing, windowing, model shapes)
├── models/                             # Saved checkpoints (best_nt_classifier.pth, gitignored)
├── reports/                            # Benchmark JSON and 300 DPI PNG figures
├── requirements.txt                    # Pinned Python dependencies
└── run.bat                             # One-click Windows launcher (FastAPI + Vite)
```

---

## Data Sources & Credits

1. **NCBI ClinVar Database (GRCh38)**:
   * **Purpose**: Provides gold-standard clinical significance labels (`Pathogenic`, `Likely pathogenic`, `Benign`, `Likely benign`, `VUS`) and disease phenotypes for supervised training and clinical variant lookup.
   * **Format**: Indexed into a local SQLite database (`data/clinvar.db`, 4.62M records) for sub-millisecond querying.
2. **GRCh38 Human Reference Genome (Ensembl / UCSC)**:
   * **Purpose**: Primary assembly FASTA (`Homo_sapiens.GRCh38.dna.primary_assembly.fa`) queried via `pyfaidx` to extract Indel-safe 510 bp centered Ref/Alt windows.
3. **The 1000 Genomes Project (Phase 3)**:
   * **Purpose**: 49.4M population variants converted to ZSTD Parquet (1.73 GB) used to benchmark population-frequency (MAF) regression baselines.
4. **Nucleotide Transformer v2 (InstaDeepAI)**:
   * **Purpose**: Pretrained 50M-parameter multi-species DNA foundation model (`InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`).

---

## Setup & Installation

### 1. Prerequisites
* Python 3.10+
* Node.js 18+
* NVIDIA CUDA Toolkit (CUDA 12.1 recommended for GPU training)

### 2. Python Environment Setup
```powershell
conda create -n geneenv python=3.10
conda activate geneenv

# Install PyTorch 2.5.1 with CUDA 12.1 support
pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu121

# Install pinned dependencies (includes transformers==4.49.0, peft==0.14.0, pyfaidx, fastapi)
pip install -r requirements.txt
```

### 3. Frontend Setup
```powershell
cd frontend
npm install
```

### 4. Reference Genome Placement
Place `Homo_sapiens.GRCh38.dna.primary_assembly.fa` in the project root directory (or adjust `paths.fasta_file` in `configs/config.yaml`).

---

## How to Run

### Option A: Quick Launch (Windows)
```powershell
.\run.bat
```
Starts the FastAPI backend on `http://127.0.0.1:8000` and the Vite React frontend on `http://localhost:5173`.

### Option B: Manual Launch
1. **Start the Backend**:
   ```powershell
   conda activate geneenv
   uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
   ```
2. **Start the Frontend**:
   ```powershell
   cd frontend
   npm run dev
   ```
   Open `http://localhost:5173` in a web browser.

---

## Model Training & Evaluation

Training can be executed interactively from **Tab 2 (`AI MODEL TRAINING LAB`)** in the web dashboard or directly via CLI:

```powershell
python code/train_nt_classifier.py --epochs 4 --batch-size 24 --train-samples 10000 --val-samples 2000 --test-samples 2000
```

* **Automatic Mixed Precision (FP16 AMP)** and gradient accumulation keep peak VRAM under **2.0 GB** on 4 GB GPUs.
* **Best Checkpoint Selection** automatically saves `models/best_nt_classifier.pth` (~3.2 MB LoRA + MLP head) at the epoch with highest independent validation AUC-ROC (Chr 8 & 9).
* **Automated Benchmark Reporting** exports structured metrics to `reports/nt_benchmark.json` and regenerates the 300 DPI summary figure `reports/oncovariant_v2_benchmark.png`.

---

## Security & Repository Hygiene

* Large genomic assets (`.fa`, `.fai`, `.gvf`, `.db`, `.parquet`), virtual environments, and model checkpoints (`.pth`) are excluded via `.gitignore`.
* All paths are resolved dynamically relative to the repository root via `code/config.py` with no hardcoded absolute user paths or embedded credentials.

---

## Model Performance & Benchmarks

All models are evaluated under a **strict zero-leakage chromosome-level split** on curated NCBI ClinVar (GRCh38) variants:
* **Train**: Chromosomes 1-20 excluding 8 and 9 (10,000 chromosome-stratified balanced variants: SNPs + short Indels)
* **Validation**: Chromosomes 8 and 9 (2,000 balanced variants; best Val AUC-ROC: `0.9383` at Epoch 3, SNP-Only Val AUC: `0.9045`, Val AUPRC: `0.9445`)
* **Held-Out Test**: Strictly unseen **Chromosomes 21 and 22** (2,000 balanced variants, including 1,522 pure SNPs)

![OncoVariant v2.0 Benchmark](reports/oncovariant_v2_benchmark.png)

### Ablation & Architecture Comparison (Unseen Test: Chromosomes 21 & 22)

| Metric | Baseline v1 (`ResNet-BiLSTM-Attn`, 101 bp) | **OncoVariant v2 (`Siamese NT-v2-50M + LoRA`, 510 bp)** | Gain |
| :--- | :---: | :---: | :---: |
| **Overall AUC-ROC** | `0.6058` | **`0.9330`** | **+0.3272** |
| **Overall AUPRC** | `0.6257` | **`0.9431`** | **+0.3174** |
| **Pure SNP-Only AUC-ROC** *(1,522 SNPs)* | `0.6058` | **`0.8972`** | **+0.2914** |
| **Pure SNP-Only AUPRC** | `0.6257` | **`0.8718`** | **+0.2461** |
| **F1-Score** | `0.5988` | **`0.8618`** | **+0.2630** |
| **Precision** | - | **`0.9044`** | - |
| **Sensitivity (Recall)** | `0.6203` | **`0.8230`** | **+0.2027** |
| **Specificity** | `0.5484` | **`0.9130`** | **+0.3646** |
| **Trainable Parameters / Peak VRAM** | 100% from scratch | **841K (1.48% via LoRA r=8) / 1.98 GB** | RTX 3050 4GB |

*Note: A separate regression baseline trained on 1000 Genomes raw allele frequencies (MAF) confirmed that predicting population MAF purely from local 101 bp DNA is severely underdetermined (Pearson $`r \approx 0.09`$), motivating the transition to the supervised Siamese Foundation Model architecture above.*
