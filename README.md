# FAISS Vector Search for Azure Government Databricks

**Zero-cost vector search for Databricks workspaces where Unity Catalog and Serverless Compute are unavailable** — such as Azure Government (FedRAMP/IL4+/IL5 environments).

This solution uses [FAISS](https://faiss.ai/) (Meta's open-source similarity search library) and [sentence-transformers](https://www.sbert.net/) to deliver semantic vector search entirely on your existing Databricks clusters, with no additional licensing, no external API calls, and no data leaving your environment.

---

## Table of Contents

- [Background](#background)
- [Architecture](#architecture)
- [How It Works](#how-it-works)
- [Cost](#cost)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Configuration Reference](#configuration-reference)
- [Embedding Model Options](#embedding-model-options)
- [FAISS Index Types](#faiss-index-types)
- [Query Serving Options](#query-serving-options)
- [Incremental Updates](#incremental-updates)
- [Cluster Requirements](#cluster-requirements)
- [Azure Government Feature Availability](#azure-government-feature-availability)
- [Comparison: Managed vs Self-Managed](#comparison-managed-vs-self-managed-vector-search)
- [FAQ](#faq)

---

## Background

### The Question

> *"Is there a built-in vectorization capability in Databricks that we could apply currently with no additional cost?"*

### The Answer

Databricks offers **Mosaic AI Vector Search** as a fully managed vector search capability. However, it requires two prerequisites:

1. **Unity Catalog** — not available on Azure Government
2. **Serverless Compute** — not available on Azure Government

Since neither is available in Azure Government regions (USGov Arizona, USGov Virginia), this solution provides an equivalent capability using open-source libraries that run on standard Databricks clusters at **zero additional cost**.

---

## Architecture

```
┌───────────────────────────────────────────────────────────────────────┐
│                     Azure Government Databricks                       │
│                                                                       │
│   ┌─────────────────┐     ┌────────────────────────────────────┐      │
│   │  Source Data     │────▶│  Spark Cluster                     │      │
│   │  (Delta Lake)    │     │  Pandas UDF + sentence-transformers│      │
│   └─────────────────┘     │  (distributed across all workers)  │      │
│                            └───────────────┬────────────────────┘      │
│                                            │                          │
│                                            ▼                          │
│                            ┌────────────────────────────────────┐     │
│                            │  Embeddings Delta Table            │     │
│                            │  ┌──────┬──────┬─────────┬──────┐  │     │
│                            │  │doc_id│ text │embedding│ meta │  │     │
│                            │  ├──────┼──────┼─────────┼──────┤  │     │
│                            │  │  1   │ ...  │[0.1,...]│ ...  │  │     │
│                            │  │  2   │ ...  │[0.3,...]│ ...  │  │     │
│                            │  └──────┴──────┴─────────┴──────┘  │     │
│                            └───────────────┬────────────────────┘     │
│                                            │                          │
│                                            ▼                          │
│                            ┌────────────────────────────────────┐     │
│                            │  FAISS Index Build (Driver Node)   │     │
│                            │  Auto-selects optimal index type:  │     │
│                            │  • Flat (exact, <100K vectors)     │     │
│                            │  • IVF  (approximate, <1M vectors) │     │
│                            │  • IVFPQ (compressed, >1M vectors) │     │
│                            └───────────────┬────────────────────┘     │
│                                            │                          │
│                                            ▼                          │
│                            ┌────────────────────────────────────┐     │
│                            │  DBFS / Azure Blob Storage         │     │
│                            │  index.faiss (persisted + durable) │     │
│                            └───────────────┬────────────────────┘     │
│                                            │                          │
│                                            ▼                          │
│                            ┌────────────────────────────────────┐     │
│                            │  Query Interface                   │     │
│                            │  1. Load index from DBFS           │     │
│                            │  2. Encode query text              │     │
│                            │  3. FAISS nearest-neighbor search  │     │
│                            │  4. Enrich results from Delta      │     │
│                            └────────────────────────────────────┘     │
│                                                                       │
└───────────────────────────────────────────────────────────────────────┘
```

---

## How It Works

### Step 1: Embedding Generation

Source documents are processed through an open-source [sentence-transformers](https://www.sbert.net/) model distributed across all Spark workers via Pandas UDFs. This converts unstructured text into dense 384-dimensional vector representations that capture semantic meaning.

```
"Data must be retained for 7 years..." → [0.021, -0.184, 0.093, ..., 0.041]  (384 floats)
```

Documents with similar meaning produce vectors that are close together in the embedding space — enabling "search by meaning" rather than keyword matching.

### Step 2: Embedding Storage

Vectors are stored in a **Delta Lake** table alongside the original text and metadata. Delta provides:
- ACID transactions for concurrent read/write safety
- Schema enforcement to prevent data corruption
- Time travel for auditing and debugging
- Change tracking for efficient incremental updates

### Step 3: Index Building

Embeddings are collected to the driver node where a **FAISS** index is built. The index type is automatically selected based on your dataset size (see [FAISS Index Types](#faiss-index-types)). The index is then serialized to DBFS (backed by Azure Blob Storage) for durability across cluster restarts.

### Step 4: Querying

A query notebook:
1. Loads the FAISS index from DBFS into memory
2. Encodes the user's search query into a vector using the same embedding model
3. Performs nearest-neighbor search in the FAISS index (typically 15-70ms)
4. Enriches the results with metadata from the Delta table
5. Returns ranked results with similarity scores

---

## Cost

| Component | License | Compute Cost |
|-----------|---------|-------------|
| **FAISS** | MIT License (free, open-source) | Existing cluster DBUs |
| **sentence-transformers** | Apache 2.0 (free, open-source) | Existing cluster DBUs |
| **Delta Lake** | Included with Databricks | Existing storage |
| **MLflow** | Included with Databricks | None |
| **DBFS** | Included with Databricks | Existing Azure storage account |

### Total additional licensing cost: **$0**

The only costs are the standard **cluster DBUs** consumed during:
- Embedding generation (one-time or periodic batch job)
- Index building (seconds to minutes, depending on dataset size)
- Query serving (from a running cluster)

These are part of your existing Databricks subscription.

---

## Project Structure

```
mag_vector_search/
├── README.md                              ← This file
├── CLAUDE.md                              ← AI assistant context (for development)
├── requirements.txt                       ← Python dependencies
│
├── config/
│   └── settings.py                        ← Centralized configuration
│                                             (paths, model, tuning parameters)
│
├── utils/
│   ├── __init__.py
│   ├── embedding.py                       ← Embedding generation helpers
│   │                                         (Pandas UDF factory, single-query encoder)
│   └── faiss_utils.py                     ← FAISS index management
│                                             (build, save, load, search, incremental update)
│
└── notebooks/
    ├── 00_setup_and_config.py             ← Environment setup & validation
    ├── 01_generate_embeddings.py          ← Embedding pipeline (full + incremental)
    ├── 02_build_faiss_index.py            ← Index build/update + MLflow tracking
    ├── 03_query_vector_search.py          ← Interactive query interface
    └── 04_demo_end_to_end.py             ← Full pipeline demo with sample data
```

### Notebook Descriptions

| Notebook | Purpose | When to Run |
|----------|---------|-------------|
| `00_setup_and_config` | Installs `faiss-cpu` and `sentence-transformers`, validates environment, creates DBFS directories, downloads and caches the embedding model | Once per cluster / after cluster restart |
| `01_generate_embeddings` | Reads source documents from Delta, generates embeddings via distributed Pandas UDF, writes to embeddings Delta table. Supports full rebuild and incremental modes. | When new documents are added |
| `02_build_faiss_index` | Reads embeddings from Delta, builds FAISS index (auto-selects type), persists to DBFS, logs to MLflow. Supports full rebuild and incremental. | After embedding generation |
| `03_query_vector_search` | Loads FAISS index, accepts query text via widget or API parameter, returns ranked results enriched with metadata | Ad-hoc queries or via Jobs REST API |
| `04_demo_end_to_end` | Self-contained demo: creates 15 sample government documents, generates embeddings, builds index, runs 8 test queries, demonstrates incremental update | Initial validation / demo |

---

## Quick Start

### 1. Import into Databricks

Import this repository into your Databricks workspace using one of:

**Option A — Git integration (recommended):**
- Navigate to **Workspace** → **Repos** → **Add Repo**
- Paste the Git URL and click **Create Repo**

**Option B — Manual upload:**
- Navigate to **Workspace** → **Shared** → **Import**
- Upload the files preserving the directory structure

### 2. Run the Demo

Open and run **`notebooks/04_demo_end_to_end`** on any cluster with ML Runtime 13.3+. This notebook is fully self-contained — it installs dependencies, creates sample data, and runs the full pipeline.

The demo will:
- Create 15 sample government-themed documents
- Generate embeddings using sentence-transformers
- Build a FAISS index
- Run 8 semantic search queries and display results
- Demonstrate incremental update (add 3 new docs and verify searchability)

### 3. Use with Your Data

**Initial setup:**

```
Step 1:  Load your documents into a Delta table with columns:
           - doc_id    (BIGINT)    — unique document identifier
           - text      (STRING)    — text content to embed
           - updated_at (TIMESTAMP) — when document was last modified

Step 2:  Run  01_generate_embeddings  (set Rebuild Mode = "full")

Step 3:  Run  02_build_faiss_index    (set Index Build Mode = "full")

Step 4:  Run  03_query_vector_search  (enter your query in the widget)
```

**Adding new documents later:**

```
Step 1:  Append new documents to the source Delta table

Step 2:  Run  01_generate_embeddings  (set Rebuild Mode = "incremental")

Step 3:  Run  02_build_faiss_index    (set Index Build Mode = "incremental")
```

---

## Configuration Reference

All settings are centralized in **`config/settings.py`**. Modify these to customize the pipeline for your environment:

### Storage Paths

| Setting | Default | Description |
|---------|---------|-------------|
| `PROJECT_BASE_PATH` | `dbfs:/mag_vector_search` | Root path for all project data |
| `SOURCE_DOCUMENTS_PATH` | `dbfs:/mag_vector_search/delta/source_documents` | Source documents Delta table |
| `EMBEDDINGS_PATH` | `dbfs:/mag_vector_search/delta/embeddings` | Embeddings Delta table |
| `FAISS_INDEX_FILE` | `/dbfs/mag_vector_search/faiss/index.faiss` | FAISS index file |

### Embedding Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face model for embeddings |
| `EMBEDDING_DIMENSION` | `384` | Output vector dimension |
| `EMBEDDING_BATCH_SIZE` | `64` | Batch size per Pandas UDF call |

### FAISS Index Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| `IVF_THRESHOLD` | `100,000` | Switch from exact to approximate search above this count |
| `PQ_THRESHOLD` | `1,000,000` | Switch to compressed index above this count |
| `IVF_NPROBE` | `20` | Cells to probe during search (higher = more accurate, slower) |

### Query Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| `DEFAULT_TOP_K` | `10` | Default number of results returned |
| `MAX_TOP_K` | `100` | Maximum allowed results per query |

---

## Embedding Model Options

The default model (`all-MiniLM-L6-v2`) provides a strong balance of speed and quality. Alternative models can be swapped in by updating `config/settings.py`:

| Model | Dimensions | Speed | Quality | Best For |
|-------|-----------|-------|---------|----------|
| `all-MiniLM-L6-v2` **(default)** | 384 | Fast | Good | General purpose, CPU clusters |
| `all-mpnet-base-v2` | 768 | Medium | Better | Higher accuracy requirements |
| `bge-small-en-v1.5` | 384 | Fast | Good | Alternative to MiniLM |
| `bge-base-en-v1.5` | 768 | Medium | Better | GPU clusters available |
| `all-MiniLM-L12-v2` | 384 | Medium | Good+ | Slightly better than L6 variant |

All models are:
- Open-source (Apache 2.0 or MIT licensed)
- Run locally on the cluster (no external API calls)
- Downloaded from Hugging Face Hub and cached on first use

To change models, update **both** `EMBEDDING_MODEL_NAME` and `EMBEDDING_DIMENSION` in `config/settings.py`, then do a full rebuild of embeddings and index.

---

## FAISS Index Types

The system automatically selects the optimal index type based on your dataset size:

| Dataset Size | Index Type | Search | Training | Memory per 100K vectors (384d) | Recall |
|-------------|-----------|--------|----------|-------------------------------|--------|
| **< 100K** | `IndexFlatIP` | Exact | None needed | ~150 MB | 100% |
| **100K – 1M** | `IndexIVFFlat` | Approximate | One-time (~seconds) | ~150 MB | ~95-99% |
| **> 1M** | `IndexIVFPQ` | Approximate + Compressed | One-time (~minutes) | ~12 MB | ~90-95% |

### How to read these:
- **IndexFlatIP**: Brute-force inner product search. Perfect accuracy, no setup required. Best for datasets under 100K vectors.
- **IndexIVFFlat**: Partitions vectors into Voronoi cells and only searches the nearest cells. Configurable accuracy via `IVF_NPROBE` parameter.
- **IndexIVFPQ**: Adds Product Quantization compression on top of IVF. Dramatically reduces memory usage for very large datasets with a small accuracy trade-off.

---

## Query Serving Options

Since Databricks Model Serving is not available on Azure Government, there are three patterns for serving vector search queries:

### Option A: Interactive Notebook (Simplest)

Open `03_query_vector_search`, type your query in the widget, and run the notebook.

- **Latency**: ~1-2 seconds per query
- **Best for**: Ad-hoc exploration, analyst workflows

### Option B: Databricks Jobs REST API (Recommended for Applications)

Trigger the query notebook programmatically via the Jobs REST API:

```bash
# Create a job pointing to the query notebook (one-time setup)
# Then trigger it per query:
curl -X POST \
  "https://<workspace-url>/api/2.1/jobs/run-now" \
  -H "Authorization: Bearer <your-token>" \
  -H "Content-Type: application/json" \
  -d '{
    "job_id": 12345,
    "notebook_params": {
      "query_text": "What is the data retention policy?",
      "top_k": "10"
    }
  }'
```

- **Latency**: ~2-5 seconds on a running cluster
- **Best for**: Application integration, automated workflows

### Option C: External Application (Lowest Latency)

Deploy a Flask/FastAPI service on a VM that loads the FAISS index directly from Azure Blob Storage.

- **Latency**: Milliseconds
- **Best for**: Real-time applications requiring sub-second response times
- **Trade-off**: Requires a separate VM outside Databricks

---

## Incremental Updates

The pipeline supports efficient incremental updates when new documents are added:

1. **Embedding generation** uses the `updated_at` timestamp to identify new/changed documents and only generates embeddings for those rows, merging them into the existing Delta table.

2. **FAISS index update** uses `add_with_ids` and `remove_ids` to incrementally modify the index without a full rebuild.

This means adding 100 new documents to a 1M-document corpus only requires embedding those 100 documents and adding 100 vectors to the index — not reprocessing everything.

---

## Cluster Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| **Databricks Runtime** | 13.3 LTS ML | 15.4 LTS ML or later |
| **Driver node** | Standard_DS3_v2 (14 GB) | Standard_D4ds_v5 (16 GB) |
| **Worker nodes** | 1 worker | 2+ workers for distributed embedding generation |
| **GPU** | Not required | Optional — accelerates embedding generation |

The FAISS index is built on the driver node, so driver memory should be sized to hold all vectors. Rough guide: **~1.5 GB of driver memory per 1M vectors** (at 384 dimensions).

---

## Azure Government Feature Availability

For reference, here is the current feature availability matrix for Azure Government Databricks:

| Feature | Available on Azure Gov? | Impact on This Solution |
|---------|------------------------|------------------------|
| Standard Clusters | **Yes** | Core compute for all operations |
| Delta Lake | **Yes** | Embedding and metadata storage |
| MLflow | **Yes** | Index versioning and tracking |
| DBFS | **Yes** | FAISS index persistence |
| Hive Metastore | **Yes** | Table registration (optional) |
| Databricks Jobs | **Yes** | Scheduled pipelines and query serving |
| Unity Catalog | No | Not required — uses Hive Metastore |
| Mosaic AI Vector Search | No | **Replaced by this FAISS solution** |
| Model Serving | No | Queries served from cluster notebooks |
| Serverless Compute | No | Uses classic compute clusters |
| Foundation Model APIs | No | Uses local open-source models |
| Databricks SQL | No | Queries via notebook interface |
| Databricks Apps | No | Uses Jobs REST API for integration |

*Source: [Microsoft — Azure Databricks features with limited regional availability](https://learn.microsoft.com/en-us/azure/databricks/resources/feature-region-support)*

---

## Comparison: Managed vs Self-Managed Vector Search

| Capability | Mosaic AI Vector Search | This Solution (FAISS) |
|-----------|------------------------|----------------------|
| Available on Azure Gov | No | **Yes** |
| Additional licensing cost | Serverless DBUs | **$0** |
| External API calls | Depends on config | **None (fully local)** |
| Data residency | Managed | **Full control** |
| Setup complexity | Low (managed service) | Medium (self-managed) |
| Auto-sync from Delta | Automatic | Scheduled job (configurable) |
| Managed serving endpoint | Yes | No (cluster-based) |
| Exact search | Yes | Yes (`IndexFlatIP`) |
| Approximate search | Yes | Yes (`IndexIVFFlat`) |
| Incremental updates | Automatic | Supported (manual or scheduled) |
| MLflow tracking | No | **Yes** |
| GPU acceleration | N/A | Supported |
| Index versioning | Limited | **Full (via MLflow artifacts)** |
| Max dataset size | Managed limits | Memory-limited (~10M+ vectors on 16GB) |

---

## FAQ

**Q: Does this solution require any internet access at runtime?**
A: The embedding model is downloaded from Hugging Face Hub during the first run of the setup notebook. After that, it is cached locally on the cluster. If your environment blocks internet access, you can pre-download the model files and place them on DBFS.

**Q: Can I use a different embedding model?**
A: Yes. Any model from the [sentence-transformers library](https://www.sbert.net/docs/pretrained_models.html) or Hugging Face Hub can be used. Update `EMBEDDING_MODEL_NAME` and `EMBEDDING_DIMENSION` in `config/settings.py`.

**Q: How large of a dataset can this handle?**
A: This depends on your driver node memory. As a rough guide:
- 100K documents (384d): ~60 MB index, runs on any cluster
- 1M documents (384d): ~600 MB index, needs 4+ GB driver memory
- 10M documents (384d): ~1.5 GB index (with PQ compression), needs 8+ GB

**Q: How often should I rebuild the index?**
A: Use incremental updates for new documents. A full rebuild is only needed if you change the embedding model or want to retrain IVF/PQ indexes after significant data distribution changes. Many teams run a nightly scheduled job.

**Q: Is the data secure?**
A: Yes. All processing happens within your Databricks workspace on Azure Government. No data is sent to external APIs. The embedding model runs locally on your cluster. Data at rest on DBFS is encrypted by your Azure storage account's encryption settings.

**Q: Can I use this for RAG (Retrieval-Augmented Generation)?**
A: Yes. The query notebook returns ranked document chunks with similarity scores, which can be fed as context to any LLM. The FAISS search step is the "retrieval" component of a RAG pipeline.

---

## License

This project uses the following open-source components:

- **FAISS** — MIT License (Meta AI Research)
- **sentence-transformers** — Apache License 2.0
- **Apache Spark / Delta Lake** — Apache License 2.0
- **MLflow** — Apache License 2.0
