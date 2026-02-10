# CLAUDE.md - Project Context for AI Assistants

## Project Overview

**mag_vector_search** — FAISS-based vector search implementation for Databricks on Azure Government, designed as a zero-additional-cost alternative to Mosaic AI Vector Search (which requires Unity Catalog + Serverless, neither available on Azure Gov).

## Target Environment

- **Platform**: Azure Government Databricks
- **Key Constraint**: No Unity Catalog, No Serverless, No Model Serving, No Databricks SQL
- **Available**: Standard clusters, notebooks, jobs, Delta Lake, DBFS, MLflow, Spark ML, pip/conda

## Architecture

```
Source Data → Spark Pandas UDF (sentence-transformers) → Delta Table (embeddings)
→ Driver Node (FAISS index build) → DBFS (index.faiss) → Query Notebook
```

### Key Components

| Layer | Technology |
|-------|-----------|
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` (384 dims) |
| Embedding Generation | Pandas UDF distributed across Spark workers |
| Embedding Storage | Delta Lake table |
| Vector Index | FAISS (IndexFlatIP / IndexIVFFlat / IndexIVFPQ) |
| Index Storage | DBFS (backed by Azure Blob Storage) |
| Query Serving | Databricks notebook triggered via Jobs REST API |
| Experiment Tracking | MLflow (Workspace Model Registry) |

## Project Structure

```
mag_vector_search/
├── CLAUDE.md                          # This file
├── README.md                          # Customer-facing documentation
├── requirements.txt                   # Python dependencies for cluster init
├── config/
│   └── settings.py                    # Shared configuration constants
├── utils/
│   ├── __init__.py
│   ├── embedding.py                   # Embedding generation helpers
│   └── faiss_utils.py                 # FAISS index management helpers
└── notebooks/
    ├── 00_setup_and_config.py         # Environment setup & validation
    ├── 01_generate_embeddings.py      # Embedding pipeline (full + incremental)
    ├── 02_build_faiss_index.py        # FAISS index build/update + MLflow logging
    ├── 03_query_vector_search.py      # Query interface with Delta enrichment
    └── 04_demo_end_to_end.py          # Full pipeline demo with sample data
```

## Coding Conventions

- **Notebook format**: Databricks `.py` notebook format with `# Databricks notebook source` header and `# COMMAND ----------` cell separators
- **Config**: All paths, model names, and tunable parameters are centralized in `config/settings.py`
- **DBFS paths**: Use `/dbfs/` prefix for local file API access, `dbfs:/` for Spark/DBFS API access
- **Delta paths**: All Delta tables stored under the configurable `DELTA_BASE_PATH`
- **FAISS index files**: Stored under the configurable `FAISS_INDEX_PATH`
- **Embeddings**: Always L2-normalized before indexing (enables cosine similarity via inner product)
- **ID mapping**: FAISS uses int64 IDs; documents must have a stable integer ID column

## Key Design Decisions

1. **Why FAISS over Annoy/HNSWlib**: FAISS supports `add_with_ids` and `remove_ids` for incremental updates, GPU acceleration, and has the widest Databricks community adoption.
2. **Why all-MiniLM-L6-v2**: Best speed/quality tradeoff at 384 dims. Small enough to run on CPU clusters, good enough for most semantic search tasks.
3. **Why Delta for embeddings**: Enables incremental updates via `updated_at` filtering, ACID transactions, time travel for debugging, and schema enforcement.
4. **Why IndexFlatIP as default**: Exact search with no training step. Suitable for datasets under ~100K vectors. Auto-escalates to IVF for larger datasets.

## Common Operations

### Running the full pipeline
Execute notebooks in order: `00` → `01` → `02` → `03`

### Adding new documents
1. Append new docs to the source Delta table
2. Run notebook `01` in incremental mode (`REBUILD_MODE = "incremental"`)
3. Run notebook `02` in incremental mode (`INDEX_MODE = "incremental"`)

### Querying
Run notebook `03` with widget parameter `query_text`, or trigger via Jobs REST API:
```
POST /api/2.1/jobs/run-now
{"job_id": <id>, "notebook_params": {"query_text": "...", "top_k": "10"}}
```

## Testing

- Notebook `04_demo_end_to_end.py` serves as the integration test — run it to validate the full pipeline with synthetic sample data
- All notebooks include validation cells that check row counts, index sizes, and result quality
