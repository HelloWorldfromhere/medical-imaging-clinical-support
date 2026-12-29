# Medical Imaging Clinical Decision Support System

![CI](https://github.com/HelloWorldfromhere/medical-imaging-clinical-support/actions/workflows/ci.yml/badge.svg)

> **End-to-end Clinical Decision Support System** — PyTorch CNN chest X-ray classification + RAG-powered medical literature retrieval with vector search. FastAPI backend, Docker, GCP Cloud Run deployment.

---

## Medical and Legal Disclaimer

**This is an educational demonstration project ONLY.**

- NOT intended for clinical or diagnostic use
- NOT a substitute for professional medical advice
- NOT FDA approved or clinically validated
- Do NOT use for actual medical diagnosis or treatment decisions
- For research, educational, and portfolio purposes only

All data used in this project is sourced from publicly available, legally accessible datasets. No private patient data (PHI) is used or stored at any point. See [Data Sources](#data-sources-and-legal-compliance) for full details.

---

## Project Overview

This system combines **computer vision** and **retrieval-augmented generation (RAG)** to demonstrate a full-stack ML engineering pipeline applied to medical imaging.

### Pipeline

```
Chest X-ray Image
       |
CNN Classification (EfficientNet-B3 -- PyTorch)
       |
Vector Search (MiniLM embeddings, 775 PubMed abstracts)
       |
LLM Clinical Summary with Citations
       |
FastAPI REST API -- Docker -- GCP Cloud Run
```

### Key Differentiators

- **Systematic evaluation methodology:** 3 rounds of retrieval evaluation comparing embedding models, chunking strategies and hybrid retrieval — not just "it works," but quantified trade-offs documented in ARCHITECTURE.md
- **Hybrid retrieval, tested offline:** adding BM25 keyword matching to vector search with Reciprocal Rank Fusion raised topic coverage from 60.0% to 66.7%, but lowered semantic precision from 0.562 to 0.527 (same model and chunks, 10 test cases). The deployed app uses vector search only
- **Custom semantic evaluation metric:** Cosine similarity between retrieved chunks and expected topic descriptions, with topic coverage scoring across 20 clinical test cases
- **Production-ready API:** FastAPI backend with health checks, Pydantic validation, Docker containerization, and GCP Cloud Run deployment

---

## Where Each Result Is Proven

| Result | Where to check |
|---|---|
| Test AUC of 0.799, the mean of 14 conditions | `test_mean_auc` in [multilabel_results.json](evaluation/multilabel_results.json) |
| 9 search configurations on 20 test cases. Best Precision@5: MiniLM 0.290, BioLORD 0.280, PubMedBERT 0.270 | [results.md](evaluation/results.md), with the score of each case in [results.json](evaluation/results.json) |
| Missed pneumonia cases, out of 390: 3 with EfficientNet-B3, 9 with ResNet50 | Confusion matrices of [EfficientNet-B3](evaluation/plots/efficientnet_b3_confusion_matrix.png) and [ResNet50](https://github.com/HelloWorldfromhere/medical-imaging-clinical-support/blob/871f848/evaluation/plots/resnet50_confusion_matrix.png) |
| 775 abstracts, no duplicates | [documents.json](pipelines/pubmed_cache/documents.json) |
| About 1.8 seconds per request: 60 ms for the image model, 20 ms for the search, 1.7 s for the LLM | Typical values, section 10 of [ARCHITECTURE.md](ARCHITECTURE.md). Every `/analyze` response includes the time of each step |
| One always-on instance (2 vCPU, 4 GB), estimated at $50 to $70 a month | Section 11 of [ARCHITECTURE.md](ARCHITECTURE.md) |
| Spark throughput from 34 to 1,640 documents per second | April 2026 benchmark, section 13 of [ARCHITECTURE.md](ARCHITECTURE.md). The same test runs on every push in [Actions](https://github.com/HelloWorldfromhere/medical-imaging-clinical-support/actions), and its speed changes from run to run |
| 16 endpoint tests on every push | [test_endpoints.py](tests/test_endpoints.py) and [Actions](https://github.com/HelloWorldfromhere/medical-imaging-clinical-support/actions) |
| 3,385 pleural thickening images first logged as 0 | [train_multilabel.py](train_multilabel.py): the count looked for "Pleural Thickening", but the data says "Pleural_Thickening". Only the log was wrong, not the training labels, and it is fixed now |
| Search results still come back if the LLM call fails, and the LLM provider is one setting (`LLM_PROVIDER`) | [llm_provider.py](api/llm_provider.py) and [main.py](api/main.py) |
| The doctor can override the condition chosen by the model | [index.html](api/index.html) and section 10 of [ARCHITECTURE.md](ARCHITECTURE.md) |
| Container health check every 30 seconds, unhealthy after 3 failures | [docker-compose.yml](docker-compose.yml) |
| PubMed abstracts loaded into PostgreSQL within the rate limit, skipping duplicates | [pubmed_etl.py](pipelines/pubmed_etl.py) |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | PyTorch, EfficientNet-B3 (transfer learning) |
| NLP / Embeddings | all-MiniLM-L6-v2 (deployed), all-mpnet-base-v2, BioLORD and PubMedBERT (compared) |
| Retrieval | Vector search with cosine similarity (deployed), hybrid BM25 + vector with Reciprocal Rank Fusion (tested offline) |
| Vector Storage | In-memory NumPy. Code for PostgreSQL + pgvector is in `rag/`, but the deployed app does not use it |
| Database | PostgreSQL 16, storing the abstracts on the development machine |
| Data Engineering | PubMed E-Utilities API, ETL pipeline, JSON cache, PySpark |
| Backend API | FastAPI (async), Pydantic v2 |
| Containerization | Docker, Docker Compose |
| Cloud | GCP Cloud Run |
| Testing and CI | pytest (16 endpoint tests), ruff, GitHub Actions |
| Evaluation | Semantic Precision, Topic Coverage, 20-case clinical test suite |

---

## Project Structure

```
medical-imaging-clinical-support/
├── README.md
├── ARCHITECTURE.md              # Design decisions and evaluation results
├── requirements.txt
├── pyproject.toml               # pytest and ruff settings
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
│
├── .github/workflows/
│   └── ci.yml                   # Lint, 16 endpoint tests, Spark scale test
│
├── api/
│   ├── __init__.py
│   ├── main.py                  # FastAPI application (8 endpoints)
│   ├── schemas.py               # Pydantic request/response models
│   ├── cnn_inference.py         # Image model predictions and thresholds
│   ├── llm_provider.py          # LLM call, provider set by an environment variable
│   └── index.html               # Frontend page
│
├── rag/
│   ├── __init__.py
│   ├── embedding_pipeline.py    # Embedding generation and comparison
│   └── retrieval_pipeline.py    # Vector search + prompt + generation
│
├── models/
│   ├── cnn_trainer.py           # Phase 1: ResNet50 and EfficientNet-B3, binary
│   ├── multilabel_visualizer.py # Plots for the 14-condition model
│   └── visualizer.py            # Training curves and confusion matrices
│
├── evaluation/
│   ├── __init__.py
│   ├── test_cases.json          # 20-case clinical evaluation set
│   ├── rag_evaluator.py         # Keyword-based evaluation (Round 1-2)
│   ├── semantic_evaluator.py    # Semantic evaluation (Round 3)
│   ├── results.json             # Detailed per-case scores
│   ├── results.md               # Comparison tables for ARCHITECTURE.md
│   ├── semantic_results.json    # Saved semantic scores (MiniLM, 20 cases)
│   ├── multilabel_results.json  # Test results of the 14-condition model
│   └── plots/                   # CNN training curves, confusion matrices
│
├── pipelines/
│   ├── pubmed_etl.py            # PubMed API ingestion (PostgreSQL)
│   ├── pubmed_fetch_json.py     # PubMed fetch to JSON cache
│   ├── spark_corpus_pipeline.py # PySpark pipeline and scale test
│   └── pubmed_cache/
│       └── documents.json       # 775 PubMed abstracts (0 duplicates)
│
├── database/
│   └── schema.sql               # PostgreSQL schema
│
├── scripts/                     # Development and evaluation utilities
│   ├── test_chunking.py         # Chunking strategy comparison
│   ├── test_advanced_retrieval.py  # Vector, hybrid and reranked search
│   ├── test_improvements.py     # More chunks, title prefixes, larger model
│   ├── test_targeted_improvements.py  # BM25 weight and relevance floor
│   ├── test_spotcheck.py        # Visual chunk inspection
│   └── fetch_weak_conditions.py # Targeted corpus expansion
│
├── tests/
│   ├── conftest.py              # Mocked models and data
│   └── test_endpoints.py        # 16 endpoint tests
│
├── train_multilabel.py          # Phase 2: 14-condition model training
├── run_evaluation.py            # Full evaluation entry point
├── test_final_optimization.py   # Embedding models compared with hybrid search
└── test_api.py                  # Quick check against a running server
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Frontend landing page |
| GET | `/health` | Service health check (corpus loaded, chunk count) |
| GET | `/conditions` | List of supported conditions (14 pathologies + Normal) |
| GET | `/stats` | Corpus size, embedding model, retrieval config |
| POST | `/predict` | Upload a chest X-ray and get condition predictions |
| POST | `/analyze` | Full pipeline: X-ray, CNN prediction, retrieval, clinical summary |
| POST | `/retrieve` | Retrieve top-k relevant chunks for a clinical query |
| POST | `/query` | Full RAG pipeline: retrieve + generate clinical summary |

### Example Request

```bash
curl -X POST http://localhost:8080/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "65-year-old male with bilateral lobar consolidation, history of COPD"}'
```

### Example Response

```json
{
  "query": "65-year-old male with bilateral lobar consolidation, history of COPD",
  "chunks": [
    {
      "chunk_text": "Community-acquired pneumonia in patients with COPD...",
      "similarity": 0.586,
      "doc_id": "pubmed_12345",
      "chunk_index": 3
    }
  ],
  "retrieval_latency_ms": 23.5,
  "total_latency_ms": 25.1
}
```

Interactive API documentation available at `/docs` (Swagger UI) when the server is running.

---

## Quickstart

### Prerequisites
- Python 3.10+
- PostgreSQL 15+ (optional — runs in-memory without it)
- Docker Desktop (for containerized deployment)

### Run Locally

```bash
git clone https://github.com/HelloWorldfromhere/medical-imaging-clinical-support.git
cd medical-imaging-clinical-support
pip install -r requirements.txt
uvicorn api.main:app --port 8080
```

Visit `http://localhost:8080/docs` for the interactive API playground.

### Run with Docker

```bash
docker compose up --build
```

Visit `http://localhost:8080/docs` — the container loads the embedding model and indexes 775 documents on startup (~40s).

### Run the Tests

```bash
# 16 endpoint tests (models and data are mocked, so no server, GPU or database is needed)
pip install pytest pytest-asyncio httpx
python -m pytest tests/ -v

# Quick check against a running server: start the server in one terminal, then in another:
python test_api.py
```

### Continuous Integration

GitHub Actions runs three checks on every push and pull request to `main` ([ci.yml](.github/workflows/ci.yml)):

1. Linting with ruff
2. The 16 endpoint tests with pytest
3. A PySpark scale test that splits and deduplicates 775 to 38,750 documents (the 775 abstracts copied up to 50 times)

In the April 2026 benchmark, throughput rose from 34 documents per second at 775 documents to 1,640 at 38,750, because Spark's start-up time is spread over more work. Plain Python is still faster at these sizes. Details are in section 13 of [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Evaluation Results

### CNN Model Comparison

Phase 1, NORMAL against PNEUMONIA, on 624 test images (390 with pneumonia):

| Model | Accuracy | Missed Pneumonia Cases | Decision |
|---|---|---|---|
| ResNet50 | 85.9% | 9 of 390 | Rejected |
| EfficientNet-B3 | 85.4% | 3 of 390 | **Selected** |

**Decision:** EfficientNet-B3 selected — fewer missed pneumonia cases is critical in medical imaging where false negatives have severe consequences.

Phase 2, 14 conditions on NIH ChestX-ray14: mean test AUC 0.799, from 0.910 for emphysema to 0.672 for pneumonia.

### RAG Retrieval Evaluation (3 Rounds)

**Round 1-2:** Keyword-based evaluation across 3 embedding models and 3 chunking strategies. In Round 1, MiniLM outperformed BioBERT and PubMedBERT, which were not trained for similarity tasks. Round 2 replaced them with medical models that were (BioLORD and S-PubMedBERT). Best Precision@5 on 20 test cases: MiniLM 0.290, BioLORD 0.280, S-PubMedBERT 0.270.

**Round 3:** Semantic evaluation with hybrid retrieval, on 582 abstracts and 10 test cases. Best offline configuration:

| Parameter | Value |
|---|---|
| Embedding Model | all-mpnet-base-v2 (768-dim) |
| Chunking | Recursive, 800 chars, 80 overlap |
| Retrieval | Hybrid BM25 (2x weight) + vector, RRF fusion |
| Candidates | 40 initial, relevance floor 0.30, final k=7 |

| Metric | Before tuning | Best |
|---|---|---|
| Semantic Precision | 0.543 | 0.562 |
| Topic Coverage | 70.0% | 76.7% |

This configuration runs only in the test scripts. The deployed app uses MiniLM, 450-character chunks and vector search with k=7.

**Key finding:** Cross-encoder reranking (negative result) degraded performance: semantic precision fell from 0.527 to 0.470 and topic coverage from 66.7% to 60.0%.

Full methodology and decision rationale in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Corpus

- 775 PubMed abstracts (0 duplicates after content-hash deduplication)
- Built in 4 stages: 228 → 256 → 582 → 775
- Coverage verified for 15+ clinical conditions
- Sourced via PubMed E-Utilities API with dual-path ETL (PostgreSQL + JSON cache)

---

## Data Sources and Legal Compliance

All data used in this project is publicly available and legally accessible:

| Dataset | Source | License | Usage |
|---|---|---|---|
| Chest X-ray Dataset | NIH / Kaggle | Public Domain | CNN training and evaluation |
| PubMed Abstracts | NLM E-Utilities API | Free public access | RAG knowledge base (775 docs) |

PubMed API usage complies with NLM terms of service. Rate limits respected. All abstracts cited with PMID. No private, identifiable, or HIPAA-protected patient data is used at any stage.

---

## About

Built as a portfolio project demonstrating full-stack ML engineering: from model selection and systematic evaluation to production API deployment.

**Author:** Ion Turcan, Bachelor of Computer Science, Concordia University (May 2026)

**Other work:** [3rd place of 80 teams](https://mila.quebec/en/news/building-safer-ai-for-youth-mental-health-a-national-hackathon-delivers-groundbreaking-results) ($2,000 prize, team of 5), Mila x Bell x Kids Help Phone AI Safety Hackathon — built a multilingual safety filter for youth mental health chats

**Contact:** [LinkedIn](https://www.linkedin.com/in/ionel-turcan-ab6890234/) | [GitHub](https://github.com/HelloWorldfromhere)

---

## License

MIT License — see [LICENSE](LICENSE) for details.

This project is for educational and research purposes only. See [Medical Disclaimer](#medical-and-legal-disclaimer) above.
