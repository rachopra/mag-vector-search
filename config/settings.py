# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # Configuration Settings
# MAGIC Shared configuration constants for the vector search pipeline.
# MAGIC Import this notebook using `%run ../config/settings` from other notebooks.

# COMMAND ----------

# =============================================================================
# Storage Paths
# =============================================================================

# Base path for all project data on DBFS
PROJECT_BASE_PATH = "dbfs:/mag_vector_search"

# Delta table paths (Spark-style dbfs:/ prefix)
DELTA_BASE_PATH = f"{PROJECT_BASE_PATH}/delta"
SOURCE_DOCUMENTS_PATH = f"{DELTA_BASE_PATH}/source_documents"
EMBEDDINGS_PATH = f"{DELTA_BASE_PATH}/embeddings"

# FAISS index paths (local filesystem /dbfs/ prefix for faiss.write_index)
FAISS_INDEX_DIR = "/dbfs/mag_vector_search/faiss"
FAISS_INDEX_FILE = f"{FAISS_INDEX_DIR}/index.faiss"
FAISS_METADATA_FILE = f"{FAISS_INDEX_DIR}/index_metadata.json"

# MLflow experiment
MLFLOW_EXPERIMENT_NAME = "/mag_vector_search/faiss_index_tracking"

# =============================================================================
# Embedding Model Configuration
# =============================================================================

# Model from Hugging Face Hub — runs locally on cluster, no API calls
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Batch size for Pandas UDF embedding generation
# Adjust based on cluster memory — larger = faster but more memory
EMBEDDING_BATCH_SIZE = 64

# =============================================================================
# FAISS Index Configuration
# =============================================================================

# Threshold for switching from flat (exact) to IVF (approximate) index
IVF_THRESHOLD = 100_000

# Number of Voronoi cells for IVF index (auto-calculated if None)
# Rule of thumb: sqrt(n_vectors) for balanced speed/recall
IVF_NLIST = None

# Number of cells to probe during IVF search (higher = more accurate, slower)
IVF_NPROBE = 20

# Product Quantization settings (for very large datasets > 1M vectors)
PQ_THRESHOLD = 1_000_000
PQ_M = 48  # Number of sub-quantizers (must divide EMBEDDING_DIMENSION evenly)
PQ_NBITS = 8  # Bits per sub-quantizer code

# =============================================================================
# Query Defaults
# =============================================================================

DEFAULT_TOP_K = 10
MAX_TOP_K = 100

# =============================================================================
# Pipeline Configuration
# =============================================================================

# Document ID column name — must be a unique integer column
DOC_ID_COLUMN = "doc_id"

# Text column to embed
TEXT_COLUMN = "text"

# Metadata columns to preserve alongside embeddings
METADATA_COLUMNS = ["title", "source", "category"]

# Timestamp column for incremental processing
UPDATED_AT_COLUMN = "updated_at"

# COMMAND ----------

# Print configuration summary when notebook is run
print("=" * 60)
print("MAG Vector Search - Configuration")
print("=" * 60)
print(f"  Embedding Model:    {EMBEDDING_MODEL_NAME}")
print(f"  Embedding Dimension: {EMBEDDING_DIMENSION}")
print(f"  Source Docs Path:   {SOURCE_DOCUMENTS_PATH}")
print(f"  Embeddings Path:    {EMBEDDINGS_PATH}")
print(f"  FAISS Index File:   {FAISS_INDEX_FILE}")
print(f"  MLflow Experiment:  {MLFLOW_EXPERIMENT_NAME}")
print(f"  IVF Threshold:      {IVF_THRESHOLD:,} vectors")
print("=" * 60)
