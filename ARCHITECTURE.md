# Architecture Documentation
## Medical Imaging + RAG Clinical Decision Support System

> **Purpose:** This document records every significant architectural decision made during development — what was chosen, what alternatives were considered, and *why*.

> **Live Demo:** currently offline, can be relaunched on request

---

## Table of Contents

1. [Project Phases](#1-project-phases)
2. [Dataset Decisions](#2-dataset-decisions)
3. [CNN Architecture](#3-cnn-architecture)
4. [Training Configuration](#4-training-configuration)
5. [Model Evaluation & Selection](#5-model-evaluation--selection)
6. [Per-Class Threshold Optimization](#6-per-class-threshold-optimization)
7. [Database Design](#7-database-design)
8. [ETL Pipeline Design](#8-etl-pipeline-design)
9. [RAG System Design — Phase 3](#9-rag-system-design--phase-3)
10. [Full Pipeline Architecture](#10-full-pipeline-architecture)
11. [Deployment Architecture — Phase 4](#11-deployment-architecture--phase-4)
12. [Testing & CI/CD Pipeline](#12-testing--cicd-pipeline)
13. [Spark Corpus Scaling Pipeline](#13-spark-corpus-scaling-pipeline)
14. [Frontend UX & Sample Case System](#14-frontend-ux--sample-case-system)
15. [Key Learnings & Trade-offs](#15-key-learnings--trade-offs)

## 1. Project Phases

| Phase | Scope | Status | Rationale |
|-------|-------|--------|-----------|
| **Phase 1** | Binary CNN classifier (NORMAL vs PNEUMONIA) | ✅ Complete | Establish baseline, validate training pipeline, prove clinical metric reasoning |
| **Phase 2** | Multi-label CNN classifier (ChestX-ray14, 14 conditions) | ✅ Complete | Real clinical utility requires multi-condition detection |
| **Phase 3** | RAG pipeline — PubMed literature retrieval per detected condition | ✅ Complete | LLM-powered clinical context for each detected pathology |
| **Phase 4** | FastAPI + Docker + GCP Cloud Run deployment | ✅ Complete | Public deployment (the demo is currently offline) |

**Why phase it this way?**
Starting with binary classification validates the entire training pipeline (data loading, augmentation, GPU training, evaluation) on a well-understood problem before scaling to 14-class multi-label classification. A common mistake is attempting full complexity before the infrastructure is proven.

---

## 2. Dataset Decisions

### Phase 1: Kaggle Chest X-Ray Images (Pneumonia)

**Dataset:** Paul Mooney / Guangzhou Women and Children's Medical Center
**Size:** 5,856 images | 2 classes: NORMAL, PNEUMONIA
**Split:** 5,216 train / 16 val / 624 test

### Phase 2: NIH ChestX-ray14

**Dataset:** NIH Clinical Center ChestX-ray14
**Size:** 112,120 images | 14 pathology labels | Multi-label
**Images used:** Every image with a finding, plus an equal number without one (`load_data()` in `train_multilabel.py`)
**Split:** Patient-level split (80/10/10) to prevent data leakage — images from the same patient never appear in both train and test.

| Option | Size | Classes | Pros | Cons |
|--------|------|---------|------|------|
| Kaggle Chest X-Ray | 5,856 | 2 | Fast iteration, clean labels | Binary only, limited clinical utility |
| **ChestX-ray14 (NIH)** | **112,120** | **14** | **Multi-label, production-realistic** | **42GB, complex training** |
| MIMIC-CXR | 227,827 | 14+ | Largest dataset, radiology reports | Requires credentialed access |

**Rationale:** ChestX-ray14 is the standard benchmark for chest X-ray classification. Multi-label capability is essential — patients frequently present with multiple conditions simultaneously (e.g., pneumonia + effusion + consolidation).

---

## 3. CNN Architecture

### Phase 2: EfficientNet-B3 Multi-Label

**Architecture:** EfficientNet-B3 with custom multi-label head
**Pre-training:** ImageNet weights (frozen first 6 blocks)
**Classifier:** Dropout(0.4) → Linear(1536, 14)
**Loss:** BCEWithLogitsLoss (multi-label binary cross-entropy)

| Option | Parameters | Result | Rationale |
|--------|-----------|-----|-----------|
| ResNet50 | 25.6M | Phase 1: 85.9% accuracy, 9 of 390 pneumonia cases missed | Solid baseline, well-understood |
| **EfficientNet-B3** | **12.2M** | **Phase 1: 85.4% accuracy, 3 of 390 missed. Phase 2: test AUC 0.799** | **Fewest missed cases, half the parameters** |
| DenseNet121 | 8.0M | Not trained | Common in CheXNet papers, fewer parameters |

Phase 1 was measured on 624 test images. Confusion matrices: [EfficientNet-B3](evaluation/plots/efficientnet_b3_confusion_matrix.png) and [ResNet50](https://github.com/HelloWorldfromhere/medical-imaging-clinical-support/blob/871f848/evaluation/plots/resnet50_confusion_matrix.png).

**Why EfficientNet-B3 over ResNet50?**
It missed 3 pneumonia cases against 9 for ResNet50, with half the parameters. ResNet50 was slightly more accurate overall, but in screening a missed case is worse than a false alarm. The B3 variant balances performance and training time on a laptop GPU (RTX 3060, 6GB). Freezing the first 6 feature blocks reduces trainable parameters while preserving low-level feature extraction from ImageNet pre-training.

---

## 4. Training Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Optimizer | AdamW | Standard for fine-tuning, adaptive learning rates |
| Learning rate | 1e-4 | Lower than training from scratch — fine-tuning requires smaller updates |
| Weight decay | 1e-5 | Light regularization |
| Batch size | 16 | Fits in 6GB VRAM with EfficientNet-B3 |
| Image size | 224×224 | Standard ImageNet size, lighter than the 300×300 EfficientNet-B3 was designed for |
| Epochs | Up to 15 (best at 9, stopped at 14) | Patience=5, min_delta=0.001 |
| Augmentation | RandomCrop(256→224), HorizontalFlip, Rotation(±10°), ColorJitter | Medical images benefit from conservative augmentation |
| GPU | NVIDIA RTX 3060 Laptop (6GB) | Trained locally |

---

## 5. Model Evaluation & Selection

### Phase 2: Multi-Label Results (14 Conditions)

**Best Validation AUC:** 0.8197 (epoch 9, early stopped at epoch 14)
**Test AUC:** 0.7993

#### Per-Class AUC (test set)

| Condition | AUC |
|-----------|-----|
| Emphysema | 0.910 |
| Edema | 0.883 |
| Cardiomegaly | 0.876 |
| Pneumothorax | 0.866 |
| Effusion | 0.860 |
| Pleural Thickening | 0.826 |
| Mass | 0.790 |
| Consolidation | 0.789 |
| Atelectasis | 0.782 |
| Fibrosis | 0.766 |
| Hernia | 0.761 |
| Nodule | 0.709 |
| Infiltration | 0.700 |
| Pneumonia | 0.672 |

Source: `evaluation/multilabel_results.json`. The test set holds patients the model never saw in training.

**Pneumonia (0.672) and Infiltration (0.700)** are the weakest classes. "Infiltration" is a non-specific radiological term that overlaps with other conditions (pneumonia, consolidation, edema), and pneumonia often presents as subtle infiltrates, so the two are inherently hard to separate.

---

## 6. Per-Class Threshold Optimization

**Problem:** Using a fixed 0.5 threshold for all conditions produced poor F1 scores (mean F1 = 0.161 on the test set). Multi-label classification with imbalanced classes requires per-class threshold tuning.

**Method:** F1-optimal grid search over 100 thresholds (0.05–0.95) per class, on 11,196 images from 3,081 patients. Same approach used in the Mila AI Safety Hackathon for threshold optimization. The script is in the project history: [fix_2_optimize_thresholds.py](https://github.com/HelloWorldfromhere/medical-imaging-clinical-support/blob/7aaf23f/fix_2_optimize_thresholds.py).

**Limit of this result:** The script split the patients in a different order from `train_multilabel.py`, so these images include patients the model was trained on. The thresholds were also chosen and scored on the same images. The AUC values below are therefore higher than the test scores in section 5, and the F1 gain is optimistic. A fair measure would choose the thresholds on the validation patients and score them on the test patients.

**Results on these images:**

| Condition | AUC | Optimal Threshold | F1 @ 0.5 | F1 @ Optimal | Improvement |
|-----------|-----|-------------------|----------|--------------|-------------|
| Effusion | 0.902 | 0.368 | 0.576 | 0.593 | +3% |
| Hernia | 0.923 | 0.223 | 0.444 | 0.545 | +23% |
| Emphysema | 0.953 | 0.241 | 0.461 | 0.519 | +13% |
| Pneumothorax | 0.910 | 0.241 | 0.345 | 0.475 | +38% |
| Cardiomegaly | 0.910 | 0.214 | 0.293 | 0.450 | +54% |
| Atelectasis | 0.833 | 0.305 | 0.277 | 0.444 | +60% |
| Infiltration | 0.737 | 0.250 | 0.191 | 0.434 | +127% |
| Mass | 0.857 | 0.214 | 0.258 | 0.400 | +55% |
| Nodule | 0.799 | 0.141 | 0.160 | 0.336 | +110% |
| Edema | 0.916 | 0.259 | 0.173 | 0.330 | +91% |
| Pleural Thickening | 0.857 | 0.132 | 0.063 | 0.302 | +379% |
| Consolidation | 0.833 | 0.223 | 0.063 | 0.293 | +365% |
| Fibrosis | 0.869 | 0.132 | 0.041 | 0.218 | +432% |
| Pneumonia | 0.814 | 0.123 | 0.000 | 0.120 | ∞ |

**Mean F1 on these images: 0.239 → 0.390**

**Key insight:** Most optimal thresholds are well below 0.5 (range: 0.12–0.37). This makes sense for rare conditions — a model trained on imbalanced data assigns lower probabilities to rare classes, so lowering the threshold captures more true positives without excessive false positives.

Thresholds saved to `models/checkpoints/optimal_thresholds.json` and loaded by the inference module at startup.

---

## 7. Database Design

**Engine:** PostgreSQL 16, storing the abstracts on the development machine. The code for vector search with pgvector is in `rag/`, but the deployed app runs without a database: `api/main.py` sets `use_postgres=False` and keeps the vectors in memory.

| Option | Pros | Cons | Decision |
|--------|------|------|----------|
| SQLite | Zero setup, single file | No vector search, no concurrency | Phase 1 prototyping only |
| **PostgreSQL + pgvector** | **Vector search, production-grade, ACID** | **Setup complexity** | **Selected, not used by the deployed app** |
| Pinecone | Managed vector DB | Vendor lock-in, cost | Not needed at this scale |

**Rationale:** PostgreSQL with pgvector handles both relational data (corpus metadata) and vector similarity search (embeddings) in a single database. This avoids the complexity of maintaining separate stores. At 775 documents / 4,705 chunks, a managed vector database like Pinecone would be over-engineering, and the vectors also fit in the app's memory.

---

## 8. ETL Pipeline Design

**Source:** PubMed API (NCBI E-utilities)
**Corpus:** 775 PubMed abstracts → 4,705 chunks (0 duplicates after deduplication)

| Pipeline Stage | Implementation | Rationale |
|---------------|---------------|-----------|
| Fetch | `pubmed_fetch_json.py` — PubMed API queries | Targeted queries per condition |
| Cache | `pipelines/pubmed_cache/documents.json` | JSON cache enables reproducible builds |
| Chunk | Recursive paragraph splitter (450 characters, 50 overlap) | Preserves clinical context at paragraph boundaries |
| Embed | MiniLM (`all-MiniLM-L6-v2`) | Small general-purpose sentence transformer (80MB) |
| Index | In-memory vector index (NumPy, cosine similarity) | Built at startup, fast retrieval |

These are the settings of the deployed app. The best offline configuration (section 9) and the Spark pipeline (section 13) use 800-character chunks and MPNet.

**Scheduling:** Manual execution via Python scripts. Airflow was considered but rejected — at 775 documents, the setup overhead exceeds the automation benefit. A migration path to Airflow is documented if corpus grows beyond 5,000 documents.

---

## 9. RAG System Design — Phase 3

### 9.1 Evaluation Framework

**Why keyword evaluation was not enough:** The first two rounds used keyword matching (checking if expected terms appeared in retrieved chunks). This misses relevant chunks that use synonyms or related concepts. A chunk about "alveolar opacity" is relevant to pneumonia but contains no pneumonia keyword.

**Semantic evaluation (Round 3):**
- **Semantic Precision (Sem-P):** For each retrieved chunk, its best cosine similarity with an expected topic, averaged over the chunks
- **Topic Coverage (Top-Cov):** Percentage of expected topics matched by at least one retrieved chunk (similarity above 0.45)

**Where the scores come from:** Round 2 is saved in `evaluation/results.json`. One Round 3 run with 20 test cases is saved in `evaluation/semantic_results.json` (MiniLM, fixed 512, vector only: Sem-P 0.501, Top-Cov 52.5%). The other Round 3 scores come from the output of the scripts named below, run in March 2026 with 582 abstracts. The corpus has 775 abstracts now, so a new run will give different scores.

**Limits:** The test lists are short, and each script has its own, so compare rows within a table. Similarity is measured with the same model that does the search, so scores from different models are only a guide.

### 9.2 Embedding Model Comparison

**Round 1:** MiniLM outperformed BioBERT and PubMedBERT, which were not trained for similarity tasks.

**Round 2:** Medical models that were trained for similarity tasks. Best keyword Precision@5 of each model, over 3 chunking strategies, 20 test cases and 256 abstracts:

| Model | Precision@5 |
|-------|-------------|
| **all-MiniLM-L6-v2** | **0.290** |
| BioLORD-2023-M | 0.280 |
| S-PubMedBert-MS-MARCO | 0.270 |

**Round 3:** Hybrid search, recursive 800-character chunks, top 5 chunks, 10 test cases (`test_final_optimization.py`):

| Model | Dim | Size | Sem-P | Top-Cov | Decision |
|-------|-----|------|-------|---------|----------|
| all-MiniLM-L6-v2 | 384 | 80MB | 0.549 | 63.3% | Used in the deployed app |
| **all-mpnet-base-v2** | 768 | 420MB | **0.552** | **73.3%** | **Best offline** |
| BioLORD-2023-M | 768 | 420MB | 0.528 | 66.7% | Biomedical training did not help here |

**What this shows:** In every round, the best score came from a general-purpose model, not a medical one.

### 9.3 Chunking Strategy Comparison

5 strategies tested with MiniLM and vector search, top 5 chunks, 5 queries (`scripts/test_chunking.py`):

| Strategy | Chunks | Average characters | Sem-P | Top-Cov | Decision |
|----------|--------|--------------------|-------|---------|----------|
| Fixed 256 | 4,590 | 236 | 0.573 | 60.0% | Too small, fragments context |
| Fixed 512 | 2,413 | 450 | 0.569 | **80.0%** | Best coverage, but arbitrary boundaries |
| Fixed 1000 | 1,431 | 817 | 0.581 | 70.0% | Arbitrary boundaries |
| **Recursive paragraph (800)** | **2,239** | **491** | **0.592** | 70.0% | **Best offline, paragraph-aware** |
| Full abstract (2000) | 926 | 1,178 | 0.552 | 60.0% | Too large, dilutes relevance |

**Why recursive paragraph?** It splits at paragraph boundaries first, preserving complete clinical thoughts. Fixed-size chunking can split a sentence about treatment in half, losing the connection between diagnosis and intervention.

### 9.4 Retrieval Strategy

**Search methods** with MiniLM, top 5 chunks, 10 test cases (`scripts/test_advanced_retrieval.py`):

| Method | Chunking | Sem-P | Top-Cov |
|--------|----------|-------|---------|
| Vector only | Fixed 512 | 0.536 | 63.3% |
| Vector only | Recursive 800 | **0.562** | 60.0% |
| Hybrid BM25 + vector | Recursive 800 | 0.527 | **66.7%** |
| Hybrid + cross-encoder reranking | Recursive 800 | 0.470 | 60.0% |

**What hybrid search adds:** A query for "Pneumothorax chest tube insertion" needs exact term matching (BM25 finds "chest tube") and semantic understanding (vectors find "intercostal drainage"). Here it covered more topics but lowered precision.

**Negative result:** The cross-encoder (`ms-marco-MiniLM-L-6-v2`) lowered both scores. It was trained on web search queries, not clinical cases.

**Tuning the hybrid search** with MPNet, recursive 800, 10 test cases (`scripts/test_targeted_improvements.py`):

| BM25 weight | Candidates | Relevance floor | Chunks kept | Sem-P | Top-Cov |
|-------------|------------|-----------------|-------------|-------|---------|
| 1× | 20 | None | 5 | 0.543 | 70.0% |
| 1× | 20 | None | 7 | 0.526 | 73.3% |
| 2× | 20 | None | 7 | 0.478 | 73.3% |
| 1.5× | 30 | 0.30 | 7 | 0.542 | 76.7% |
| 2× | 30 | 0.30 | 10 | 0.521 | 76.7% |
| **2×** | **40** | **0.30** | **7** | **0.562** | **76.7%** |

**Why a relevance floor?** Without it, low-relevance chunks get passed to the LLM, which can generate plausible-sounding but unsupported claims. Giving BM25 double weight only helped together with this floor and a wide first search.

### 9.5 Deployed App and Best Offline Configuration

| Setting | Deployed app (`api/main.py`) | Best offline configuration |
|---------|------------------------------|----------------------------|
| Embedding model | all-MiniLM-L6-v2 (384-dim, 80MB) | all-mpnet-base-v2 (768-dim, 420MB) |
| Chunking | Recursive, 450 characters, 50 overlap | Recursive, 800 characters, 80 overlap |
| Search | Vector only, in memory | Hybrid BM25 (2×) + vector, Reciprocal Rank Fusion |
| Chunks sent to the LLM | k=7 | k=40 → 7, relevance floor 0.30 |

The best offline configuration has not been moved into the app, and the app's own settings have no semantic score yet.

---

## 10. Full Pipeline Architecture

```
User uploads chest X-ray
        │
        ▼
┌─────────────────────┐
│  EfficientNet-B3    │
│  CNN Classification │
│  (14 conditions)    │
│  Test AUC: 0.799    │
└────────┬────────────┘
         │ Per-class optimized thresholds
         │ Confidence check (>15% required)
         ▼
┌─────────────────────┐     ┌──────────────────────┐
│  Condition-Focused  │────▶│  Doctor Override      │
│  Query Augmentation │     │  (manual selection)   │
└────────┬────────────┘     └──────────────────────┘
         │
         ▼
┌─────────────────────┐
│  Vector Search      │
│  MiniLM, in memory  │
│  k=7                │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  LLM Generation     │
│  Llama 3.3 70B      │
│  via Groq API       │
│  Clinical summary   │
└─────────────────────┘
```

**Pipeline latency (typical):**
- CNN inference: ~60ms
- RAG retrieval: ~20ms
- LLM generation: ~1700ms
- **Total: ~1.8 seconds**

**Doctor override:** When the CNN's top prediction is below 15% confidence, or no condition passes its own threshold, the frontend displays "No significant findings detected — select a condition manually if clinical suspicion warrants." The doctor can always override the CNN prediction regardless of confidence, ensuring clinical judgment takes precedence over AI classification.

**Condition-focused query augmentation:** When a condition is selected (by CNN or doctor), the query is augmented with disease-specific medical terms. For example, selecting "Pneumonia" appends "pneumonia community-acquired empiric antibiotics CURB-65 chest radiograph treatment" to improve retrieval specificity.

---

## 11. Deployment Architecture — Phase 4

### Infrastructure

| Component | Choice | Rationale |
|-----------|--------|-----------|
| **Runtime** | GCP Cloud Run | Auto-scaling, managed SSL, pay-per-request |
| **Region** | northamerica-northeast1 (Montreal) | Data residency, low latency for Canadian users |
| **Container** | Docker (python:3.11-slim) | Reproducible builds, isolated dependencies |
| **LLM** | Groq API (Llama 3.3 70B) | Fast inference (~1.7s), free tier, swappable via env var |
| **Min instances** | 1 | Eliminates cold starts |
| **Resources** | 2 vCPU, 4GB RAM | Sufficient for model loading + inference |
| **Timeout** | 300s | Accommodates LLM generation latency |

### API Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/` | Frontend landing page |
| GET | `/health` | Health check (corpus, model status) |
| GET | `/stats` | Corpus and index statistics |
| GET | `/conditions` | List of 15 options (14 conditions + Normal) |
| POST | `/predict` | Upload X-ray → CNN predictions |
| POST | `/analyze` | Full pipeline: X-ray → CNN → RAG → LLM |
| POST | `/retrieve` | Text query → RAG retrieval |
| POST | `/query` | Text query → RAG → LLM summary |

### Docker Image Contents

```
/app
├── api/                     # FastAPI application + frontend
├── rag/                     # Retrieval pipeline
├── evaluation/              # Evaluation framework
├── pipelines/pubmed_cache/  # 775 PubMed abstracts (JSON)
└── models/checkpoints/
    ├── efficientnet_b3_multilabel_best.pth  # ~48MB
    └── optimal_thresholds.json              # Per-class thresholds
```

### Cost

Running with `min-instances=1` was estimated at $50-70/month for idle time. The demo is currently offline.

---

## 12. Testing & CI/CD Pipeline

### Automated Testing

**Framework:** pytest with FastAPI TestClient
**Tests:** 16 endpoint tests covering all 8 API routes

| Test Category | Tests | What It Validates |
|---------------|-------|-------------------|
| GET /health | 1 | Corpus loaded, CNN model status, chunk count |
| GET /stats | 1 | Embedding model, retrieval config, condition count |
| GET /conditions | 1 | All 15 conditions returned (14 pathologies + Normal) |
| GET / | 1 | Landing page returns HTML |
| POST /retrieve | 4 | Valid queries, condition augmentation, validation rejection |
| POST /query | 3 | Full RAG pipeline, defaults, confidence validation |
| POST /predict | 3 | Image upload, non-image rejection, missing file handling |
| POST /analyze | 2 | Full pipeline (CNN → RAG → LLM), query context passthrough |

**Mocking strategy:** All heavy dependencies (RAG pipeline, CNN model, LLM provider) are replaced with lightweight mock objects via `unittest.mock.patch`. Tests run in ~6 seconds without a database, GPU, or loaded corpus. This isolates API contract testing from model quality testing (which is handled by the evaluation suite in `evaluation/`).

### CI/CD Pipeline

**Platform:** GitHub Actions
**Trigger:** Every push to `main` and every pull request targeting `main`

| Step | Tool | Purpose |
|------|------|---------|
| Lint | ruff | Catches style issues, unused imports, formatting errors |
| Unit tests | pytest | Validates all API endpoints respond correctly |
| Spark pipeline | PySpark scale test | Verifies corpus processing pipeline at 1x–50x scale |

**Environment:** Ubuntu + Python 3.11 + Java 17 (Temurin). PySpark requires JVM; Java is provisioned via `actions/setup-java`.

| Decision | Alternative | Rationale |
|----------|-------------|-----------|
| GitHub Actions over Jenkins | Jenkins requires self-hosted server | Zero infrastructure, free for public repos |
| ruff over flake8 | flake8 is slower, less comprehensive | ruff is 10–100x faster, handles import sorting |
| Mocked tests over live integration | Live tests need DB + model | Fast CI (<30s), no secrets needed |

---

## 13. Spark Corpus Scaling Pipeline

### Motivation

The sequential ETL pipeline (load → chunk → embed → store) processes documents one at a time. At 775 documents this takes seconds, but a corpus of 10K–100K documents would take much longer, mostly in the embedding step. Apache Spark can spread the work across partitions and machines.

### Pipeline Architecture

```
JSON corpus (775+ docs)
        |
        v
+-------------------------+
|  Stage 1: Ingest        |  Load JSON -> Spark DataFrame
|  createDataFrame()      |  with explicit StructType schema
+--------+----------------+
         |
         v
+-------------------------+
|  Stage 2: Clean         |  Spark SQL: trim, filter,
|  Column operations      |  coalesce, length validation
+--------+----------------+
         |
         v
+-------------------------+
|  Stage 3: Chunk         |  UDF + posexplode
|  RecursiveCharText      |  (800 char, 80 overlap)
|  Splitter               |  Paragraph-aware boundaries
+--------+----------------+
         |
         v
+-------------------------+
|  Stage 4: Deduplicate   |  dropDuplicates(content_hash)
|  MD5 content hashing    |  Removes cross-document duplicates
+--------+----------------+
         |
         v
+-------------------------+
|  Stage 5: Embed         |  mapPartitions -- model loaded
|  MPNet (768-dim)        |  ONCE per partition, batch encode
|  Batched inference      |  (production ML inference pattern)
+--------+----------------+
         |
         v
+-------------------------+
|  Stage 6: Write         |  Parquet output (columnar,
|  Parquet format         |  compressed, schema-preserving)
+-------------------------+
```

### Key Design Decisions

| Decision | Alternative | Rationale |
|----------|-------------|-----------|
| `createDataFrame()` over `read.json()` | Spark JSON reader | Our corpus is a JSON array, not JSON Lines; Spark expects one object per line |
| UDF + `posexplode` for chunking | `mapPartitions` | UDF integrates with DataFrame API; splitter is lightweight (no model to load) |
| `mapPartitions` for embedding | UDF | Model loaded once per partition (~500MB x 4 partitions) vs once per row (thousands of loads) |
| Parquet output over JSON | JSON, CSV | Columnar, compressed, schema-preserving -- industry standard for data pipelines |
| MD5 content hash dedup | Exact text matching | Hash comparison is O(1) per row; scales to millions of chunks via Spark shuffle |

### Scale Test Results

Benchmarked in April 2026 on GitHub Actions CI (standard Ubuntu runner, 2 partitions, Python 3.11, Java 17):

| Scale | Documents | Chunks | Chunk (ms) | Dedup (ms) | Total (ms) | Throughput |
|-------|-----------|--------|------------|------------|------------|------------|
| 1x | 775 | 2,919 | 9,020 | 2,932 | 22,868 | 34 docs/sec |
| 5x | 3,875 | 6,092 | 8,633 | 2,755 | 15,275 | 254 docs/sec |
| 10x | 7,750 | 9,962 | 8,792 | 3,210 | 16,051 | 483 docs/sec |
| 25x | 19,375 | 21,582 | 9,464 | 4,337 | 18,823 | 1,029 docs/sec |
| 50x | 38,750 | 40,932 | 10,522 | 6,439 | 23,626 | 1,640 docs/sec |

**Key insight:** Chunking time remains near-constant (9-10.5s) as document count scales 50x. Throughput rises from 34 to 1,640 docs/sec because Spark's JVM startup overhead is amortized over more data. Dedup time scales sub-linearly due to Spark's shuffle-based `dropDuplicates`.

**Note:** Splitting and deduplicating this text is light work, so sequential Python is still faster than Spark at every size in this table. Spark is a scaling tool, not a small-data tool: it would pay off with heavier work per document, such as embedding, or with data too large for one machine.

---

## 14. Frontend UX & Sample Case System

- 15 sample cases (14 conditions and a normal X-ray) with synced dual-dropdown (image + clinical description)
- Two-shine UX: green glow for results, dark gold for next action, auto-clear after 4s
- MIN_CONFIDENCE lowered from 0.30 → 0.15 to stop blocking legitimate detections
- needs_manual_selection flag when no condition exceeds threshold
- Click propagation fix on classify/remove buttons

---

## 15. Key Learnings & Trade-offs

| Decision | What We Sacrificed | What We Gained |
|----------|-------------------|----------------|
| EfficientNet-B3 over ResNet50 | Slightly lower accuracy (85.4% against 85.9%) | Fewer missed pneumonia cases (3 against 9), half the parameters |
| Per-class thresholds over fixed 0.5 | Per-class tuning complexity | Higher mean F1 on the tuning images (section 6) |
| MPNet over BioLORD (offline) | No biomedical pre-training | Higher topic coverage (73.3% against 66.7%) |
| MiniLM over MPNet (deployed app) | Lower scores in the offline tests | 80MB model instead of 420MB |
| Recursive 800 over fixed 512 (offline) | Lower topic coverage (70% against 80%) | Paragraph-aware splitting preserves clinical context, higher Sem-P |
| Hybrid BM25+vector over vector-only (offline) | Added complexity, lower Sem-P | Catches exact medical terms vectors miss |
| Relevance threshold filtering (offline) | May return fewer chunks | Reduces hallucination risk from noise chunks |
| Semantic over keyword evaluation | More complex metric | Counts relevant chunks that use other words |
| Groq over OpenAI/Anthropic API | Less capable model | Free tier, fast inference, swappable via env var |
| GCP Cloud Run over bare VM | Less control | Auto-scaling, managed SSL, zero ops |
| min-instances=1 over 0 | ~$50-70/month cost | Eliminates cold starts |
| Patient-level data split | Fewer training images per patient | Prevents data leakage, honest evaluation metrics |
| Doctor override over CNN-only | Added UI complexity | Clinical judgment always takes precedence |
| MIN_CONFIDENCE 0.15 over 0.30 | Some low-confidence predictions shown | Stops blocking legitimate detections like Infiltration |
| 15 fixed samples over random | Curation effort | Every visitor tries the same known cases |
| pytest + GitHub Actions CI over manual testing | CI setup time | Automated quality gate, catches regressions on every push |
| PySpark scale test in CI | Adds ~30s to pipeline | Checks the Spark steps at 1x–50x scale on every push |
| Spark pipeline next to the sequential ETL | Slower than plain Python at the sizes tested | The same steps can run on more data and more machines |

---

## Change Log

| Date | Change | Author |
|------|--------|--------|
| 2026-03-06 | Initial ARCHITECTURE.md — Phase 1 complete | Ion Turcan |
| 2026-03-27 | Phase 3 RAG evaluation — 2 rounds, 9 configurations each | Ion Turcan |
| 2026-03-28 | Advanced retrieval: semantic metrics, hybrid search, corpus expansion to 775 | Ion Turcan |
| 2026-03-29 | Updated Section 8 with Round 3 results, improvement trajectory, final config | Ion Turcan |
| 2026-04-04 | Phase 2 CNN results (AUC 0.82), per-class threshold optimization (+63% F1) | Ion Turcan |
| 2026-04-04 | Phase 4 deployment documentation, full pipeline architecture | Ion Turcan |
| 2026-04-04 | Restructured document: added sections 6, 10, 11 | Ion Turcan |
| 2026-04-06 | Added pytest test suite (16 tests), GitHub Actions CI/CD pipeline | Ion Turcan |
| 2026-04-06 | Added PySpark corpus scaling pipeline with 6-stage ETL and scale benchmarks | Ion Turcan |
| 2026-04-07 | CI/CD pipeline: 16 pytest + flake8 + PySpark scale test via GitHub Actions | Ion Turcan |
| 2026-04-07 | Frontend UX: synced dual-dropdown, 15 NIH sample cases, two-shine system | Ion Turcan |
| 2026-04-07 | Fixed MIN_CONFIDENCE (0.30→0.15), click propagation, PR workflow | Ion Turcan |
| 2026-12-28 | Marked the live demo as offline, replaced the CPU count in the Spark benchmark with the runner type | Ion Turcan |
| 2026-12-29 | Checked against the code and the saved results: deployed search settings, per-class AUC, Round 3 scores, threshold method, GPU, Spark note | Ion Turcan |
