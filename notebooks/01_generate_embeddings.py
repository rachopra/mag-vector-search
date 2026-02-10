# Databricks notebook source

# MAGIC %md
# MAGIC # 01 - Generate Embeddings
# MAGIC
# MAGIC This notebook generates vector embeddings from source documents using sentence-transformers,
# MAGIC distributed across the Spark cluster via Pandas UDFs.
# MAGIC
# MAGIC **Supports two modes:**
# MAGIC - **Full rebuild**: Re-embed all documents
# MAGIC - **Incremental**: Only embed new/changed documents since last run
# MAGIC
# MAGIC **Prerequisites:** Cluster with DBR ML Runtime 13.3+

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

# Widget for selecting rebuild mode
dbutils.widgets.dropdown("rebuild_mode", "full", ["full", "incremental"], "Rebuild Mode")
REBUILD_MODE = dbutils.widgets.get("rebuild_mode")
print(f"Rebuild mode: {REBUILD_MODE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Read Source Documents
# MAGIC
# MAGIC Expects a Delta table at `SOURCE_DOCUMENTS_PATH` with at minimum:
# MAGIC - `doc_id` (BIGINT) — unique document identifier
# MAGIC - `text` (STRING) — text content to embed
# MAGIC - `updated_at` (TIMESTAMP) — when the document was last modified
# MAGIC
# MAGIC Optional metadata columns are preserved but not embedded.

# COMMAND ----------

from pyspark.sql import functions as F

# Read source documents
source_df = spark.read.format("delta").load(SOURCE_DOCUMENTS_PATH)

print(f"Source documents schema:")
source_df.printSchema()

total_docs = source_df.count()
print(f"Total source documents: {total_docs:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Determine Documents to Process

# COMMAND ----------

if REBUILD_MODE == "incremental":
    # Check if embeddings table exists and find the latest timestamp
    try:
        existing_embeddings = spark.read.format("delta").load(EMBEDDINGS_PATH)
        max_timestamp = existing_embeddings.agg(F.max(UPDATED_AT_COLUMN)).collect()[0][0]
        print(f"Last embedding timestamp: {max_timestamp}")

        # Filter to only new/changed documents
        docs_to_process = source_df.filter(F.col(UPDATED_AT_COLUMN) > max_timestamp)
        n_to_process = docs_to_process.count()
        print(f"Documents to process (incremental): {n_to_process:,}")

        if n_to_process == 0:
            print("No new documents to process. Exiting.")
            dbutils.notebook.exit("No new documents to process.")

    except Exception as e:
        print(f"No existing embeddings found ({e}). Falling back to full rebuild.")
        REBUILD_MODE = "full"
        docs_to_process = source_df
else:
    docs_to_process = source_df
    print(f"Documents to process (full rebuild): {total_docs:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Generate Embeddings
# MAGIC
# MAGIC Uses a Pandas UDF to distribute embedding generation across all worker nodes.
# MAGIC The sentence-transformers model is loaded once per worker and reused across batches.

# COMMAND ----------

# Create the embedding UDF
embedding_udf = create_embedding_udf(EMBEDDING_MODEL_NAME, EMBEDDING_BATCH_SIZE)

# Select columns to keep and generate embeddings
select_columns = [DOC_ID_COLUMN, TEXT_COLUMN, UPDATED_AT_COLUMN] + [
    col for col in METADATA_COLUMNS if col in docs_to_process.columns
]

embeddings_df = (
    docs_to_process
    .select(select_columns)
    .withColumn("embedding", embedding_udf(F.col(TEXT_COLUMN)))
    .withColumn("embedded_at", F.current_timestamp())
)

# Repartition for balanced processing across workers
n_partitions = max(docs_to_process.count() // 1000, 4)
embeddings_df = embeddings_df.repartition(n_partitions)

print(f"Embedding generation configured:")
print(f"  Model: {EMBEDDING_MODEL_NAME}")
print(f"  Dimension: {EMBEDDING_DIMENSION}")
print(f"  Batch size: {EMBEDDING_BATCH_SIZE}")
print(f"  Partitions: {n_partitions}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Write Embeddings to Delta

# COMMAND ----------

if REBUILD_MODE == "full":
    # Full overwrite
    (
        embeddings_df
        .write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(EMBEDDINGS_PATH)
    )
    print(f"Full rebuild complete. Embeddings written to: {EMBEDDINGS_PATH}")
else:
    # Incremental merge: update existing rows, insert new ones
    from delta.tables import DeltaTable

    if DeltaTable.isDeltaTable(spark, EMBEDDINGS_PATH):
        delta_table = DeltaTable.forPath(spark, EMBEDDINGS_PATH)

        (
            delta_table.alias("existing")
            .merge(
                embeddings_df.alias("new"),
                f"existing.{DOC_ID_COLUMN} = new.{DOC_ID_COLUMN}"
            )
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute()
        )
        print(f"Incremental merge complete. Embeddings updated at: {EMBEDDINGS_PATH}")
    else:
        # First run — write as new table
        (
            embeddings_df
            .write
            .format("delta")
            .mode("overwrite")
            .save(EMBEDDINGS_PATH)
        )
        print(f"Initial embeddings written to: {EMBEDDINGS_PATH}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Validate Results

# COMMAND ----------

result_df = spark.read.format("delta").load(EMBEDDINGS_PATH)
result_count = result_df.count()

print(f"Embeddings table: {EMBEDDINGS_PATH}")
print(f"Total rows: {result_count:,}")
result_df.printSchema()

# Validate embedding dimension
sample = result_df.select("embedding").limit(1).collect()
if sample:
    actual_dim = len(sample[0]["embedding"])
    print(f"Embedding dimension: {actual_dim} (expected {EMBEDDING_DIMENSION})")
    assert actual_dim == EMBEDDING_DIMENSION, f"Dimension mismatch: {actual_dim} != {EMBEDDING_DIMENSION}"

# Show sample
display(result_df.select(DOC_ID_COLUMN, TEXT_COLUMN, "embedded_at").limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Output Summary

# COMMAND ----------

output = {
    "mode": REBUILD_MODE,
    "documents_processed": docs_to_process.count(),
    "total_embeddings": result_count,
    "embeddings_path": EMBEDDINGS_PATH,
    "embedding_model": EMBEDDING_MODEL_NAME,
    "embedding_dimension": EMBEDDING_DIMENSION,
}
print(output)
dbutils.notebook.exit(str(output))
