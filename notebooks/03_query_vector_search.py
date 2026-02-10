# Databricks notebook source

# MAGIC %md
# MAGIC # 03 - Query Vector Search
# MAGIC
# MAGIC This notebook provides the query interface for the FAISS vector search system.
# MAGIC It loads the persisted FAISS index, encodes a query, and returns the most similar
# MAGIC documents enriched with metadata from Delta Lake.
# MAGIC
# MAGIC **Usage:**
# MAGIC - **Interactive**: Enter query text in the widget and run the notebook
# MAGIC - **Programmatic**: Trigger via Databricks Jobs REST API with `notebook_params`
# MAGIC
# MAGIC ```
# MAGIC POST /api/2.1/jobs/run-now
# MAGIC {"job_id": <id>, "notebook_params": {"query_text": "...", "top_k": "10"}}
# MAGIC ```
# MAGIC
# MAGIC **Prerequisites:** Run `02_build_faiss_index` first.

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

# MAGIC %run ../utils/embedding

# COMMAND ----------

# MAGIC %run ../utils/faiss_utils

# COMMAND ----------

import numpy as np
import json
from pyspark.sql import functions as F

# COMMAND ----------

# MAGIC %md
# MAGIC ## Query Parameters

# COMMAND ----------

dbutils.widgets.text("query_text", "What is the data retention policy?", "Query Text")
dbutils.widgets.text("top_k", str(DEFAULT_TOP_K), "Top K Results")

query_text = dbutils.widgets.get("query_text")
top_k = min(int(dbutils.widgets.get("top_k")), MAX_TOP_K)

print(f"Query: \"{query_text}\"")
print(f"Top K: {top_k}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Load FAISS Index
# MAGIC
# MAGIC The index is loaded from DBFS into memory on the driver node.
# MAGIC For a long-running query service, keep the index in memory across queries
# MAGIC by running this cell once and reusing the `index` variable.

# COMMAND ----------

index = load_index(FAISS_INDEX_FILE)

# Load index metadata
if os.path.exists(FAISS_METADATA_FILE):
    with open(FAISS_METADATA_FILE, "r") as f:
        index_metadata = json.load(f)
    print(f"Index metadata: {json.dumps(index_metadata, indent=2)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Encode Query

# COMMAND ----------

import os
import time

start_time = time.time()

query_vector = encode_single_query(query_text, EMBEDDING_MODEL_NAME)

encode_time_ms = (time.time() - start_time) * 1000
print(f"Query encoded in {encode_time_ms:.1f} ms")
print(f"Query vector shape: {query_vector.shape}")
print(f"Query vector norm: {np.linalg.norm(query_vector[0]):.6f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Search FAISS Index

# COMMAND ----------

start_time = time.time()

distances, result_ids = search_index(
    index=index,
    query_vectors=query_vector,
    top_k=top_k,
    nprobe=IVF_NPROBE,
)

search_time_ms = (time.time() - start_time) * 1000
print(f"FAISS search completed in {search_time_ms:.1f} ms")
print(f"Result IDs: {result_ids[0].tolist()}")
print(f"Distances (similarity scores): {distances[0].tolist()}")

# Filter out -1 IDs (FAISS returns -1 for empty slots)
valid_mask = result_ids[0] != -1
valid_ids = result_ids[0][valid_mask].tolist()
valid_distances = distances[0][valid_mask].tolist()
print(f"Valid results: {len(valid_ids)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Enrich Results from Delta
# MAGIC
# MAGIC Look up the original documents and metadata from the embeddings Delta table
# MAGIC using the IDs returned by FAISS.

# COMMAND ----------

if len(valid_ids) > 0:
    # Read enrichment data from the embeddings table
    enrichment_columns = [DOC_ID_COLUMN, TEXT_COLUMN] + [
        col for col in METADATA_COLUMNS
        if col in spark.read.format("delta").load(EMBEDDINGS_PATH).columns
    ]

    results_df = (
        spark.read.format("delta").load(EMBEDDINGS_PATH)
        .filter(F.col(DOC_ID_COLUMN).isin(valid_ids))
        .select(enrichment_columns)
    )

    # Convert to pandas for joining with distances
    results_pdf = results_df.toPandas()

    # Add similarity scores and rank
    id_to_score = dict(zip(valid_ids, valid_distances))
    id_to_rank = {id_: rank + 1 for rank, id_ in enumerate(valid_ids)}

    results_pdf["similarity_score"] = results_pdf[DOC_ID_COLUMN].map(id_to_score)
    results_pdf["rank"] = results_pdf[DOC_ID_COLUMN].map(id_to_rank)
    results_pdf = results_pdf.sort_values("rank")

    print(f"\nSearch Results for: \"{query_text}\"")
    print("=" * 80)
    for _, row in results_pdf.iterrows():
        print(f"\n  Rank {row['rank']} | Score: {row['similarity_score']:.4f} | ID: {row[DOC_ID_COLUMN]}")
        text_preview = row[TEXT_COLUMN][:200] + "..." if len(str(row[TEXT_COLUMN])) > 200 else row[TEXT_COLUMN]
        print(f"  {text_preview}")
    print("=" * 80)
else:
    results_pdf = None
    print("No results found.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Display Results

# COMMAND ----------

if results_pdf is not None:
    # Convert back to Spark DataFrame for display widget
    results_spark_df = spark.createDataFrame(results_pdf)
    display(results_spark_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Performance Summary

# COMMAND ----------

performance = {
    "query_text": query_text,
    "top_k": top_k,
    "encode_time_ms": round(encode_time_ms, 1),
    "search_time_ms": round(search_time_ms, 1),
    "total_time_ms": round(encode_time_ms + search_time_ms, 1),
    "results_returned": len(valid_ids),
    "index_size": int(index.ntotal),
}
print(json.dumps(performance, indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Return Results (for programmatic use)

# COMMAND ----------

# When triggered via Jobs REST API, this returns the results as a JSON string
if results_pdf is not None:
    output = results_pdf[["rank", DOC_ID_COLUMN, "similarity_score", TEXT_COLUMN]].to_json(orient="records")
else:
    output = "[]"

dbutils.notebook.exit(output)
