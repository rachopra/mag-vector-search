# Databricks notebook source

# MAGIC %md
# MAGIC # 04 - End-to-End Demo
# MAGIC
# MAGIC This notebook demonstrates the full FAISS vector search pipeline with sample data.
# MAGIC It creates synthetic documents, generates embeddings, builds an index, and runs queries.
# MAGIC
# MAGIC **Use this to:**
# MAGIC - Validate the pipeline works on your cluster
# MAGIC - Understand each step of the process
# MAGIC - Estimate performance for your dataset size
# MAGIC
# MAGIC **Prerequisites:** Cluster with DBR ML Runtime 13.3+

# COMMAND ----------

# MAGIC %md
# MAGIC ## Install Dependencies

# COMMAND ----------

# MAGIC %pip install faiss-cpu sentence-transformers --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup

# COMMAND ----------

# MAGIC %run ../config/settings

# COMMAND ----------

# MAGIC %run ../utils/embedding

# COMMAND ----------

# MAGIC %run ../utils/faiss_utils

# COMMAND ----------

import numpy as np
import json
import os
import time
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, LongType, StringType, TimestampType

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Create Sample Documents
# MAGIC
# MAGIC We create a small corpus of sample documents across different categories
# MAGIC to demonstrate semantic search capabilities.

# COMMAND ----------

sample_documents = [
    # Data governance & compliance
    (1, "Data Retention Policy", "government_policy", "All classified data must be retained for a minimum of 7 years in accordance with federal records management regulations. Data destruction requires approval from the records management officer and must follow NIST SP 800-88 guidelines for media sanitization."),
    (2, "Access Control Requirements", "security", "Multi-factor authentication is required for all systems containing sensitive data. Role-based access control must be implemented with the principle of least privilege. Access reviews must be conducted quarterly."),
    (3, "Encryption Standards", "security", "All data at rest must be encrypted using AES-256 or equivalent FIPS 140-2 validated cryptographic modules. Data in transit must use TLS 1.2 or higher. Key management must follow NIST SP 800-57 guidelines."),

    # Cloud & infrastructure
    (4, "Cloud Security Requirements", "infrastructure", "All cloud deployments must be in FedRAMP authorized environments. Azure Government regions are approved for CUI and classified workloads. Data sovereignty requirements mandate that all data remains within US boundaries."),
    (5, "Network Segmentation Policy", "infrastructure", "Production environments must be isolated from development and testing networks. Microsegmentation should be implemented using zero-trust architecture principles. All inter-segment traffic must be logged and monitored."),
    (6, "Disaster Recovery Plan", "infrastructure", "Recovery Time Objective (RTO) is 4 hours for mission-critical systems. Recovery Point Objective (RPO) is 1 hour. Backup systems must be geographically separated and tested quarterly."),

    # Data analytics & AI
    (7, "Machine Learning Model Governance", "analytics", "All ML models deployed in production must be registered in the model registry with documentation of training data, performance metrics, and bias assessments. Models must be retrained at least annually."),
    (8, "Data Quality Standards", "analytics", "Data pipelines must implement automated quality checks including completeness, consistency, accuracy, and timeliness validations. Data quality scores must be logged and monitored with alerts for scores below threshold."),
    (9, "Analytics Platform Architecture", "analytics", "The analytics platform uses Delta Lake for the data lakehouse layer, Apache Spark for distributed processing, and MLflow for experiment tracking and model management. All components run on Azure Government Databricks."),

    # HR & operations
    (10, "Employee Onboarding Procedures", "hr", "New employees must complete security awareness training within 30 days of hire. Background investigations must be completed before granting access to any government systems. All personnel must sign non-disclosure agreements."),
    (11, "Incident Response Procedures", "security", "Security incidents must be reported within 1 hour of detection. The incident response team must be activated within 2 hours. A root cause analysis report must be submitted within 72 hours of incident closure."),
    (12, "Budget Allocation for IT Infrastructure", "operations", "Annual IT infrastructure budget is allocated across cloud services (40%), cybersecurity (25%), personnel (20%), and hardware refresh (15%). Cloud migration projects receive priority funding from the modernization fund."),

    # Technical documentation
    (13, "API Integration Standards", "technical", "All APIs must use RESTful design principles with OpenAPI 3.0 specification documentation. Authentication uses OAuth 2.0 with JWT tokens. Rate limiting is enforced at 1000 requests per minute per client."),
    (14, "Database Management Guidelines", "technical", "Production databases must have automated backups every 6 hours. Schema changes require a change advisory board review. Performance monitoring must track query latency at the 95th and 99th percentiles."),
    (15, "Vector Search Implementation Guide", "technical", "FAISS vector search provides approximate nearest neighbor search without requiring Unity Catalog or serverless compute. Embeddings are generated using sentence-transformers and stored in Delta Lake. The FAISS index is persisted to DBFS for durability."),
]

# Create DataFrame
schema = StructType([
    StructField(DOC_ID_COLUMN, LongType(), False),
    StructField("title", StringType(), True),
    StructField("category", StringType(), True),
    StructField(TEXT_COLUMN, StringType(), False),
])

sample_data = [(doc_id, title, category, text) for doc_id, title, category, text in sample_documents]
source_df = spark.createDataFrame(sample_data, schema)
source_df = source_df.withColumn(UPDATED_AT_COLUMN, F.current_timestamp())
source_df = source_df.withColumn("source", F.lit("demo"))

# Write to Delta
(
    source_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(SOURCE_DOCUMENTS_PATH)
)

print(f"Created {len(sample_documents)} sample documents at {SOURCE_DOCUMENTS_PATH}")
display(source_df.select(DOC_ID_COLUMN, "title", "category", TEXT_COLUMN))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Generate Embeddings

# COMMAND ----------

print(f"Generating embeddings with {EMBEDDING_MODEL_NAME}...")
start_time = time.time()

embedding_udf = create_embedding_udf(EMBEDDING_MODEL_NAME, EMBEDDING_BATCH_SIZE)

embeddings_df = (
    source_df
    .withColumn("embedding", embedding_udf(F.col(TEXT_COLUMN)))
    .withColumn("embedded_at", F.current_timestamp())
)

# Write embeddings to Delta
(
    embeddings_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(EMBEDDINGS_PATH)
)

embed_time = time.time() - start_time
n_docs = len(sample_documents)
print(f"Embeddings generated in {embed_time:.1f}s ({n_docs/embed_time:.1f} docs/sec)")

# Verify
result_df = spark.read.format("delta").load(EMBEDDINGS_PATH)
sample = result_df.select("embedding").limit(1).collect()
print(f"Embedding dimension: {len(sample[0]['embedding'])}")
print(f"Total embeddings: {result_df.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Build FAISS Index

# COMMAND ----------

import faiss

print("Building FAISS index...")
start_time = time.time()

# Collect to driver
pdf = result_df.select(DOC_ID_COLUMN, "embedding").toPandas()
ids = pdf[DOC_ID_COLUMN].values.astype(np.int64)
vectors = np.vstack(pdf["embedding"].values).astype(np.float32)
faiss.normalize_L2(vectors)

# Build index
index = build_index(
    vectors=vectors,
    ids=ids,
    dimension=EMBEDDING_DIMENSION,
    ivf_threshold=IVF_THRESHOLD,
)

# Save to DBFS
metadata = save_index(
    index=index,
    index_path=FAISS_INDEX_FILE,
    metadata_path=FAISS_METADATA_FILE,
    extra_metadata={
        "index_type": "full_rebuild",
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dimension": EMBEDDING_DIMENSION,
    },
)

build_time = time.time() - start_time
print(f"Index built and saved in {build_time:.1f}s")
print(f"Index metadata: {json.dumps(metadata, indent=2)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Run Sample Queries
# MAGIC
# MAGIC Let's test the vector search with several queries to demonstrate semantic search.

# COMMAND ----------

# Define test queries that test semantic understanding (not just keyword matching)
test_queries = [
    "What is the data retention policy?",
    "How do we handle security incidents?",
    "Tell me about machine learning governance",
    "What cloud regions are approved for classified data?",
    "How does the vector search system work?",
    "What encryption is required for sensitive data?",
    "How much budget goes to cybersecurity?",
    "What happens when a new employee starts?",
]

# Load index
index = load_index(FAISS_INDEX_FILE)

# Run each query
all_results = []
for query in test_queries:
    start_time = time.time()

    # Encode query
    query_vector = encode_single_query(query, EMBEDDING_MODEL_NAME)

    # Search
    distances, result_ids = search_index(index, query_vector, top_k=3, nprobe=IVF_NPROBE)

    query_time_ms = (time.time() - start_time) * 1000

    # Get valid results
    valid_mask = result_ids[0] != -1
    valid_ids = result_ids[0][valid_mask].tolist()
    valid_distances = distances[0][valid_mask].tolist()

    # Look up titles
    if valid_ids:
        matches = (
            spark.read.format("delta").load(EMBEDDINGS_PATH)
            .filter(F.col(DOC_ID_COLUMN).isin(valid_ids))
            .select(DOC_ID_COLUMN, "title")
            .toPandas()
        )
        id_to_title = dict(zip(matches[DOC_ID_COLUMN], matches["title"]))
    else:
        id_to_title = {}

    print(f"\nQuery: \"{query}\" ({query_time_ms:.0f}ms)")
    for i, (doc_id, score) in enumerate(zip(valid_ids, valid_distances)):
        title = id_to_title.get(doc_id, "Unknown")
        print(f"  {i+1}. [{score:.4f}] {title} (ID: {doc_id})")

    all_results.append({
        "query": query,
        "time_ms": round(query_time_ms, 1),
        "top_result_id": valid_ids[0] if valid_ids else None,
        "top_result_title": id_to_title.get(valid_ids[0], "N/A") if valid_ids else "N/A",
        "top_score": round(valid_distances[0], 4) if valid_distances else 0,
    })

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Results Summary

# COMMAND ----------

# Display results as a table
results_summary_df = spark.createDataFrame(all_results)
display(results_summary_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Demonstrate Incremental Update
# MAGIC
# MAGIC Add new documents and update the index incrementally.

# COMMAND ----------

# Add 3 new documents
new_documents = [
    (16, "Zero Trust Architecture", "security", "Zero trust assumes no implicit trust regardless of network location. Every access request must be verified using identity, device health, and context. Continuous monitoring and adaptive policies replace perimeter-based security."),
    (17, "Data Lake Best Practices", "analytics", "Organize data in bronze (raw), silver (cleansed), and gold (aggregated) tiers. Use Delta Lake for ACID transactions and time travel. Implement column-level statistics for query optimization."),
    (18, "FedRAMP Authorization Process", "government_policy", "FedRAMP authorization requires completing a System Security Plan (SSP), undergoing a third-party assessment, and receiving an Authority to Operate (ATO) from the Joint Authorization Board or an agency."),
]

new_schema = StructType([
    StructField(DOC_ID_COLUMN, LongType(), False),
    StructField("title", StringType(), True),
    StructField("category", StringType(), True),
    StructField(TEXT_COLUMN, StringType(), False),
])

new_data = [(doc_id, title, category, text) for doc_id, title, category, text in new_documents]
new_df = spark.createDataFrame(new_data, new_schema)
new_df = new_df.withColumn(UPDATED_AT_COLUMN, F.current_timestamp())
new_df = new_df.withColumn("source", F.lit("demo_incremental"))

# Generate embeddings for new documents
new_embeddings_df = (
    new_df
    .withColumn("embedding", embedding_udf(F.col(TEXT_COLUMN)))
    .withColumn("embedded_at", F.current_timestamp())
)

# Append to Delta table
(
    new_embeddings_df
    .write
    .format("delta")
    .mode("append")
    .save(EMBEDDINGS_PATH)
)

print(f"Added {len(new_documents)} new documents to embeddings table")

# Update FAISS index incrementally
new_pdf = new_embeddings_df.select(DOC_ID_COLUMN, "embedding").toPandas()
new_ids = new_pdf[DOC_ID_COLUMN].values.astype(np.int64)
new_vectors = np.vstack(new_pdf["embedding"].values).astype(np.float32)
faiss.normalize_L2(new_vectors)

n_added = incremental_update(index, new_vectors, new_ids)

# Save updated index
metadata = save_index(
    index=index,
    index_path=FAISS_INDEX_FILE,
    metadata_path=FAISS_METADATA_FILE,
    extra_metadata={
        "index_type": "incremental",
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dimension": EMBEDDING_DIMENSION,
    },
)

print(f"\nIndex updated: {index.ntotal} total vectors")

# COMMAND ----------

# Verify new documents are searchable
print("\nVerifying new documents are searchable:")
for query in ["What is zero trust architecture?", "How does FedRAMP work?", "Tell me about data lake tiers"]:
    query_vector = encode_single_query(query, EMBEDDING_MODEL_NAME)
    distances, result_ids = search_index(index, query_vector, top_k=1, nprobe=IVF_NPROBE)

    doc_id = result_ids[0][0]
    score = distances[0][0]

    match = (
        spark.read.format("delta").load(EMBEDDINGS_PATH)
        .filter(F.col(DOC_ID_COLUMN) == int(doc_id))
        .select("title")
        .collect()
    )
    title = match[0]["title"] if match else "Unknown"
    print(f"  \"{query}\" -> [{score:.4f}] {title} (ID: {doc_id})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Performance Summary

# COMMAND ----------

total_embeddings = spark.read.format("delta").load(EMBEDDINGS_PATH).count()
index_size_mb = os.path.getsize(FAISS_INDEX_FILE) / (1024 * 1024)

print("=" * 60)
print("DEMO COMPLETE - Pipeline Summary")
print("=" * 60)
print(f"  Total documents:       {total_embeddings}")
print(f"  Embedding model:       {EMBEDDING_MODEL_NAME}")
print(f"  Embedding dimension:   {EMBEDDING_DIMENSION}")
print(f"  Index vectors:         {index.ntotal}")
print(f"  Index size:            {index_size_mb:.2f} MB")
print(f"  Index file:            {FAISS_INDEX_FILE}")
print(f"  Embeddings Delta:      {EMBEDDINGS_PATH}")
print(f"  Source documents:      {SOURCE_DOCUMENTS_PATH}")
print("=" * 60)
print("\nThe pipeline is working correctly!")
print("You can now:")
print("  1. Replace the sample data with your real documents")
print("  2. Run 01_generate_embeddings to embed your data")
print("  3. Run 02_build_faiss_index to build the production index")
print("  4. Run 03_query_vector_search to query your data")

# COMMAND ----------

dbutils.notebook.exit("Demo completed successfully.")
