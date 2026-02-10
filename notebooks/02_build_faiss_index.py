# Databricks notebook source

# MAGIC %md
# MAGIC # 02 - Build FAISS Index
# MAGIC
# MAGIC This notebook reads embeddings from Delta Lake, builds a FAISS vector index,
# MAGIC persists it to DBFS, and logs the artifact to MLflow.
# MAGIC
# MAGIC **Supports two modes:**
# MAGIC - **Full rebuild**: Build index from all embeddings
# MAGIC - **Incremental**: Add new/updated vectors to existing index
# MAGIC
# MAGIC **Prerequisites:** Run `01_generate_embeddings` first.

# COMMAND ----------

# MAGIC %pip install faiss-cpu sentence-transformers --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

# MAGIC %run ../config/settings

# COMMAND ----------

# MAGIC %run ../utils/faiss_utils

# COMMAND ----------

import faiss
import numpy as np
import mlflow
import json
import os
from datetime import datetime

# COMMAND ----------

dbutils.widgets.dropdown("index_mode", "full", ["full", "incremental"], "Index Build Mode")
INDEX_MODE = dbutils.widgets.get("index_mode")
print(f"Index build mode: {INDEX_MODE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Read Embeddings from Delta

# COMMAND ----------

from pyspark.sql import functions as F

embeddings_df = spark.read.format("delta").load(EMBEDDINGS_PATH)
total_embeddings = embeddings_df.count()
print(f"Total embeddings in Delta: {total_embeddings:,}")

if total_embeddings == 0:
    print("ERROR: No embeddings found. Run 01_generate_embeddings first.")
    dbutils.notebook.exit("No embeddings found.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Collect Embeddings to Driver
# MAGIC
# MAGIC FAISS runs on the driver node (single machine), so we collect embeddings from Delta.
# MAGIC For very large datasets (>10M vectors), consider building the index in chunks.

# COMMAND ----------

# Collect IDs and embeddings to the driver as numpy arrays
print("Collecting embeddings to driver node...")

pdf = (
    embeddings_df
    .select(DOC_ID_COLUMN, "embedding")
    .toPandas()
)

ids = pdf[DOC_ID_COLUMN].values.astype(np.int64)
vectors = np.vstack(pdf["embedding"].values).astype(np.float32)

print(f"Collected: {len(ids):,} vectors of dimension {vectors.shape[1]}")
print(f"Memory usage: {vectors.nbytes / (1024**2):.1f} MB")

# Verify L2 normalization
sample_norms = np.linalg.norm(vectors[:10], axis=1)
print(f"Sample L2 norms (should be ~1.0): {sample_norms[:5]}")

# Re-normalize if needed (defensive)
faiss.normalize_L2(vectors)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Build or Update FAISS Index

# COMMAND ----------

if INDEX_MODE == "incremental" and os.path.exists(FAISS_INDEX_FILE):
    # --- Incremental Update ---
    print("Loading existing index for incremental update...")
    index = load_index(FAISS_INDEX_FILE)

    # Load metadata to find what was in the last build
    if os.path.exists(FAISS_METADATA_FILE):
        with open(FAISS_METADATA_FILE, "r") as f:
            prev_metadata = json.load(f)
        last_build_time = prev_metadata.get("built_at", "1970-01-01T00:00:00Z")
    else:
        last_build_time = "1970-01-01T00:00:00Z"

    print(f"Last index build: {last_build_time}")

    # Find new/updated embeddings since last build
    new_embeddings_df = (
        embeddings_df
        .filter(F.col("embedded_at") > last_build_time)
    )
    n_new = new_embeddings_df.count()

    if n_new == 0:
        print("No new embeddings since last build. Index is up to date.")
        dbutils.notebook.exit("Index already up to date.")
    else:
        print(f"Found {n_new:,} new/updated embeddings to add.")
        new_pdf = new_embeddings_df.select(DOC_ID_COLUMN, "embedding").toPandas()
        new_ids = new_pdf[DOC_ID_COLUMN].values.astype(np.int64)
        new_vectors = np.vstack(new_pdf["embedding"].values).astype(np.float32)
        faiss.normalize_L2(new_vectors)

        # Remove old versions of these IDs, then add new
        n_added = incremental_update(index, new_vectors, new_ids, remove_ids=new_ids)
        index_type = "incremental"

else:
    # --- Full Rebuild ---
    print("Building new FAISS index from scratch...")
    index = build_index(
        vectors=vectors,
        ids=ids,
        dimension=EMBEDDING_DIMENSION,
        ivf_threshold=IVF_THRESHOLD,
        pq_threshold=PQ_THRESHOLD,
        ivf_nlist=IVF_NLIST,
        pq_m=PQ_M,
        pq_nbits=PQ_NBITS,
    )
    index_type = "full_rebuild"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Set Search Parameters

# COMMAND ----------

# Set default nprobe for IVF indexes
if hasattr(index, "nprobe"):
    index.nprobe = IVF_NPROBE
    print(f"Set nprobe={IVF_NPROBE} for IVF index")

print(f"Final index stats:")
print(f"  Total vectors: {index.ntotal:,}")
print(f"  Dimension: {EMBEDDING_DIMENSION}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Persist Index to DBFS

# COMMAND ----------

metadata = save_index(
    index=index,
    index_path=FAISS_INDEX_FILE,
    metadata_path=FAISS_METADATA_FILE,
    extra_metadata={
        "index_type": index_type,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "embeddings_path": EMBEDDINGS_PATH,
        "ivf_nprobe": IVF_NPROBE if hasattr(index, "nprobe") else None,
    },
)

print("\nIndex metadata:")
print(json.dumps(metadata, indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Log to MLflow

# COMMAND ----------

mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

with mlflow.start_run(run_name=f"faiss_index_{index_type}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"):
    # Log parameters
    mlflow.log_param("index_type", index_type)
    mlflow.log_param("embedding_model", EMBEDDING_MODEL_NAME)
    mlflow.log_param("embedding_dimension", EMBEDDING_DIMENSION)
    mlflow.log_param("n_vectors", index.ntotal)
    mlflow.log_param("ivf_threshold", IVF_THRESHOLD)

    # Log metrics
    mlflow.log_metric("total_vectors", index.ntotal)
    mlflow.log_metric("index_size_mb", metadata["file_size_mb"])

    # Log index file as artifact
    mlflow.log_artifact(FAISS_INDEX_FILE, "faiss_index")
    mlflow.log_artifact(FAISS_METADATA_FILE, "faiss_index")

    print("MLflow run logged successfully.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: Validate Index with Test Query

# COMMAND ----------

# Quick validation: search for a random vector from the index
test_vector = vectors[:1].copy()
distances, result_ids = search_index(index, test_vector, top_k=5, nprobe=IVF_NPROBE)

print("Validation search (first vector in index):")
print(f"  Query ID: {ids[0]}")
print(f"  Top-5 results: {result_ids[0].tolist()}")
print(f"  Distances:      {distances[0].tolist()}")
print(f"  Self-match (should be ~1.0): {distances[0][0]:.6f}")

assert result_ids[0][0] == ids[0], "Self-match failed — index may be corrupted"
assert distances[0][0] > 0.99, f"Self-distance too low: {distances[0][0]}"
print("\nValidation passed.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Output Summary

# COMMAND ----------

output = {
    "mode": index_type,
    "total_vectors": int(index.ntotal),
    "index_file": FAISS_INDEX_FILE,
    "index_size_mb": metadata["file_size_mb"],
    "embedding_model": EMBEDDING_MODEL_NAME,
}
print(output)
dbutils.notebook.exit(str(output))
