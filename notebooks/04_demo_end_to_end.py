# Databricks notebook source

# MAGIC %md
# MAGIC # 04 - End-to-End Demo: FAISS Vector Search on Azure Government Databricks
# MAGIC
# MAGIC This notebook walks through the **complete vector search pipeline** from start to finish using sample data.
# MAGIC By the end, you'll have a working semantic search system that can find documents by meaning — not just keywords.
# MAGIC
# MAGIC ### What is Vector Search?
# MAGIC
# MAGIC Traditional search (e.g., SQL `LIKE` or full-text search) matches documents based on **exact keywords**.
# MAGIC Vector search matches documents based on **semantic meaning**. For example:
# MAGIC
# MAGIC | Query | Keyword Search Would Find | Vector Search Finds |
# MAGIC |-------|--------------------------|---------------------|
# MAGIC | "How do we handle security incidents?" | Documents containing "security" and "incidents" | **Incident Response Procedures** (even if worded differently) |
# MAGIC | "What happens when a new employee starts?" | Documents containing "employee" and "starts" | **Employee Onboarding Procedures** (understands the concept) |
# MAGIC | "How much budget goes to cybersecurity?" | Documents containing "budget" and "cybersecurity" | **Budget Allocation for IT Infrastructure** (finds the relevant policy) |
# MAGIC
# MAGIC ### How Does It Work?
# MAGIC
# MAGIC 1. **Embed** — Convert each document into a vector (a list of 384 numbers) using an AI model. Similar documents get similar vectors.
# MAGIC 2. **Index** — Load all vectors into a FAISS index, a data structure optimized for finding nearest neighbors.
# MAGIC 3. **Search** — Convert the search query into a vector using the same model, then find the closest document vectors.
# MAGIC
# MAGIC ### Why FAISS on Azure Government?
# MAGIC
# MAGIC Databricks offers a managed **Mosaic AI Vector Search** service, but it requires Unity Catalog and Serverless Compute —
# MAGIC neither of which is available on Azure Government. This solution uses **FAISS** (Meta's open-source library) and
# MAGIC **sentence-transformers** (open-source embedding models) to achieve the same result at **zero additional cost**,
# MAGIC running entirely on your existing Databricks clusters with no data leaving your environment.
# MAGIC
# MAGIC ### Pipeline Steps in This Demo
# MAGIC
# MAGIC | Step | What Happens | Key Technology |
# MAGIC |------|-------------|----------------|
# MAGIC | **Step 1** | Create 15 sample government documents | Delta Lake |
# MAGIC | **Step 2** | Convert documents into vector embeddings | sentence-transformers + Spark Pandas UDF |
# MAGIC | **Step 3** | Build a searchable FAISS index | FAISS (IndexFlatIP) |
# MAGIC | **Step 4** | Run 8 semantic search queries | FAISS nearest-neighbor search |
# MAGIC | **Step 5** | View results summary | Spark DataFrame |
# MAGIC | **Step 6** | Add 3 new documents without rebuilding | Incremental Delta append + FAISS add_with_ids |
# MAGIC | **Step 7** | Review performance metrics | Summary stats |
# MAGIC
# MAGIC **Prerequisites:** Any Databricks cluster with ML Runtime 13.3 or later.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Install Dependencies
# MAGIC
# MAGIC We install two open-source packages that are **not** pre-installed on the Databricks ML Runtime:
# MAGIC
# MAGIC - **`faiss-cpu`** — Meta's library for efficient similarity search over dense vectors. This is the core engine that makes vector search fast. ([MIT License](https://github.com/facebookresearch/faiss))
# MAGIC - **`sentence-transformers`** — A library for generating text embeddings using pre-trained transformer models. It converts text into vectors that capture semantic meaning. ([Apache 2.0 License](https://github.com/UKPLab/sentence-transformers))
# MAGIC
# MAGIC Both are free, open-source, and run entirely locally on the cluster — **no external API calls, no data leaves your environment**.
# MAGIC
# MAGIC > **Note:** `%pip install` scopes packages to this notebook's execution context. Other notebooks on the same cluster are unaffected. A Python restart is required after installation.

# COMMAND ----------

# MAGIC %pip install faiss-cpu sentence-transformers --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Configuration and Utilities
# MAGIC
# MAGIC We load three shared modules via `%run` (Databricks' way of importing notebook-as-module):
# MAGIC
# MAGIC - **`config/settings`** — Centralized configuration: file paths, model name, index tuning parameters. Change settings here to customize the pipeline for your environment.
# MAGIC - **`utils/embedding`** — Helper functions for generating embeddings, including a Pandas UDF factory that distributes embedding computation across all Spark workers.
# MAGIC - **`utils/faiss_utils`** — Helper functions for building, saving, loading, searching, and incrementally updating FAISS indexes.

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
# MAGIC We create **15 sample documents** that simulate a typical government agency's document corpus,
# MAGIC spanning six categories:
# MAGIC
# MAGIC | Category | Documents | Examples |
# MAGIC |----------|-----------|---------|
# MAGIC | **Security** | 3 | Access control, encryption standards, incident response |
# MAGIC | **Infrastructure** | 3 | Cloud security, network segmentation, disaster recovery |
# MAGIC | **Analytics / AI** | 3 | ML governance, data quality, platform architecture |
# MAGIC | **Government Policy** | 1 | Data retention policy |
# MAGIC | **HR / Operations** | 2 | Employee onboarding, budget allocation |
# MAGIC | **Technical** | 3 | API standards, database management, vector search guide |
# MAGIC
# MAGIC Each document has:
# MAGIC - **`doc_id`** (BIGINT) — Unique identifier. FAISS uses this to map vectors back to documents.
# MAGIC - **`title`** (STRING) — Human-readable title for display in search results.
# MAGIC - **`category`** (STRING) — Document category (for filtering/analysis).
# MAGIC - **`text`** (STRING) — The actual content that will be converted into a vector embedding.
# MAGIC - **`updated_at`** (TIMESTAMP) — Auto-set to current time. Used for incremental processing.
# MAGIC
# MAGIC The documents are written to a **Delta Lake** table, which provides ACID transactions,
# MAGIC schema enforcement, and time travel — the same format used for production data pipelines.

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
# MAGIC
# MAGIC This is the core "vectorization" step. We convert each document's text into a **384-dimensional vector**
# MAGIC (a list of 384 floating-point numbers) using the `sentence-transformers/all-MiniLM-L6-v2` model.
# MAGIC
# MAGIC ### What's Happening Under the Hood
# MAGIC
# MAGIC 1. **Pandas UDF Distribution** — Spark sends batches of text to each worker node in the cluster. Each worker loads the
# MAGIC    sentence-transformers model into memory and processes its batch independently. This means embedding generation
# MAGIC    scales linearly with the number of workers.
# MAGIC
# MAGIC 2. **Transformer Encoding** — The model tokenizes each text string, passes it through a 6-layer transformer neural network,
# MAGIC    and produces a fixed-size 384-dimensional vector that captures the semantic meaning of the text.
# MAGIC
# MAGIC 3. **L2 Normalization** — Each vector is normalized to unit length (L2 norm = 1.0). This allows us to use **inner product**
# MAGIC    (dot product) as a similarity metric, which is mathematically equivalent to **cosine similarity** for normalized vectors —
# MAGIC    but faster to compute.
# MAGIC
# MAGIC 4. **Delta Lake Write** — The embeddings are written to a Delta table alongside the original text and metadata.
# MAGIC    This provides a durable, versioned record of all embeddings for auditing, reprocessing, or incremental updates.
# MAGIC
# MAGIC ### About the Model
# MAGIC
# MAGIC | Property | Value |
# MAGIC |----------|-------|
# MAGIC | Model | `sentence-transformers/all-MiniLM-L6-v2` |
# MAGIC | Parameters | 22.7M |
# MAGIC | Output Dimension | 384 |
# MAGIC | Max Input Length | 256 tokens (~200 words) |
# MAGIC | License | Apache 2.0 (free, open-source) |
# MAGIC | Runs On | CPU or GPU (no external API calls) |
# MAGIC
# MAGIC The model runs **entirely locally** on your cluster. No data is sent to any external service.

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
# MAGIC
# MAGIC Now we take the embeddings stored in Delta and build a **FAISS index** — a specialized data structure
# MAGIC that enables extremely fast nearest-neighbor search over vectors.
# MAGIC
# MAGIC ### What's Happening Under the Hood
# MAGIC
# MAGIC 1. **Collect to Driver** — Embeddings are read from the Delta table and collected to the driver node as numpy arrays.
# MAGIC    FAISS operates on a single machine (the driver), not distributed across workers.
# MAGIC
# MAGIC 2. **L2 Re-normalization** — Vectors are re-normalized as a safety measure (they should already be normalized from Step 2,
# MAGIC    but floating-point serialization through Delta can introduce tiny errors).
# MAGIC
# MAGIC 3. **Index Type Auto-Selection** — The system automatically picks the best index type:
# MAGIC    - **< 100K vectors → `IndexFlatIP`** (exact brute-force search, no training, perfect recall)
# MAGIC    - **100K–1M vectors → `IndexIVFFlat`** (approximate search using Voronoi cells, ~95-99% recall)
# MAGIC    - **> 1M vectors → `IndexIVFPQ`** (approximate + compressed, ~90-95% recall, much lower memory)
# MAGIC
# MAGIC    For this demo with 15 documents, it will use `IndexFlatIP` (exact search).
# MAGIC
# MAGIC 4. **ID Mapping** — Each vector is associated with its `doc_id` via `add_with_ids()`. When a search returns results,
# MAGIC    FAISS gives back these IDs, which we use to look up the original documents in Delta.
# MAGIC
# MAGIC 5. **Persist to DBFS** — The index is serialized to a `.faiss` file on DBFS (backed by Azure Blob Storage).
# MAGIC    This means the index survives cluster restarts — you don't need to rebuild it every time.
# MAGIC
# MAGIC 6. **Metadata File** — A JSON sidecar file records the index configuration (vector count, dimension, model used, build timestamp)
# MAGIC    for operational tracking.
# MAGIC
# MAGIC ### Memory Considerations
# MAGIC
# MAGIC | Vectors | Index Type | Approx. Memory |
# MAGIC |---------|-----------|---------------|
# MAGIC | 15 (this demo) | IndexFlatIP | ~23 KB |
# MAGIC | 100K | IndexFlatIP | ~150 MB |
# MAGIC | 1M | IndexIVFFlat | ~1.5 GB |
# MAGIC | 10M | IndexIVFPQ | ~480 MB (compressed) |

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
# MAGIC ## Step 4: Run Semantic Search Queries
# MAGIC
# MAGIC Now let's test the system with **8 queries** designed to demonstrate that vector search understands
# MAGIC **meaning**, not just keywords.
# MAGIC
# MAGIC ### How a Query Works
# MAGIC
# MAGIC ```
# MAGIC User Query: "What encryption is required for sensitive data?"
# MAGIC       │
# MAGIC       ▼
# MAGIC ┌─────────────────────────────────┐
# MAGIC │ 1. Encode query with same model │  (sentence-transformers, ~15-50ms)
# MAGIC │    → query vector [0.02, ...]   │
# MAGIC └──────────────┬──────────────────┘
# MAGIC                │
# MAGIC                ▼
# MAGIC ┌─────────────────────────────────┐
# MAGIC │ 2. FAISS nearest-neighbor search│  (inner product similarity, <1ms)
# MAGIC │    → top-K document IDs + scores│
# MAGIC └──────────────┬──────────────────┘
# MAGIC                │
# MAGIC                ▼
# MAGIC ┌─────────────────────────────────┐
# MAGIC │ 3. Look up metadata from Delta  │  (doc titles, text, categories)
# MAGIC │    → enriched ranked results    │
# MAGIC └─────────────────────────────────┘
# MAGIC ```
# MAGIC
# MAGIC ### Interpreting Similarity Scores
# MAGIC
# MAGIC - Scores range from **-1.0 to 1.0** (cosine similarity via inner product on normalized vectors)
# MAGIC - **> 0.5** = Strong semantic match (query and document are about the same topic)
# MAGIC - **0.3 – 0.5** = Moderate match (related topic or shared concepts)
# MAGIC - **< 0.3** = Weak match (loosely related at best)
# MAGIC
# MAGIC ### What to Look For
# MAGIC
# MAGIC Notice that the queries below **don't need to use the exact words** in the documents.
# MAGIC For example, "How much budget goes to cybersecurity?" matches "Budget Allocation for IT Infrastructure"
# MAGIC because the model understands both are about funding and security spending.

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
# MAGIC
# MAGIC The table below summarizes all 8 queries. Every query should have correctly identified the most
# MAGIC semantically relevant document as the **top result**, with scores above 0.35.
# MAGIC
# MAGIC This demonstrates that the system understands meaning — not just keyword overlap.

# COMMAND ----------

# Display results as a table
results_summary_df = spark.createDataFrame(all_results)
display(results_summary_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Demonstrate Incremental Update
# MAGIC
# MAGIC In production, you'll frequently add new documents without wanting to rebuild the entire pipeline from scratch.
# MAGIC This step demonstrates the **incremental update** capability:
# MAGIC
# MAGIC ### What Happens
# MAGIC
# MAGIC 1. **3 new documents** are created (Zero Trust Architecture, Data Lake Best Practices, FedRAMP Authorization)
# MAGIC 2. **Embeddings are generated** for just the new documents (not the existing 15)
# MAGIC 3. **Delta table is appended** — the new embeddings are added to the existing table using `mode("append")`
# MAGIC 4. **FAISS index is updated in-place** — new vectors are added via `add_with_ids()` without rebuilding from scratch
# MAGIC 5. **Index is re-persisted** to DBFS with the updated vectors
# MAGIC
# MAGIC ### Why This Matters
# MAGIC
# MAGIC For a corpus of 1 million documents, a full rebuild might take 30+ minutes. An incremental update
# MAGIC for 100 new documents takes seconds. The pipeline uses the `updated_at` timestamp to efficiently
# MAGIC detect what has changed since the last run.
# MAGIC
# MAGIC ### Verification
# MAGIC
# MAGIC After the update, we run 3 new queries specifically targeting the new documents to confirm
# MAGIC they are immediately searchable.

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

# MAGIC %md
# MAGIC ### Verify New Documents Are Searchable
# MAGIC
# MAGIC We run 3 queries specifically targeting the newly added documents to confirm
# MAGIC the incremental update worked correctly.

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
# MAGIC ## Step 7: Performance Summary
# MAGIC
# MAGIC Final summary of everything the pipeline produced. In production with your real data, these numbers
# MAGIC will help you understand storage requirements and query performance characteristics.
# MAGIC
# MAGIC | Metric | What It Tells You |
# MAGIC |--------|-------------------|
# MAGIC | **Total documents** | Number of documents indexed and searchable |
# MAGIC | **Embedding dimension** | Size of each vector (384 = good balance of speed and quality) |
# MAGIC | **Index vectors** | Should match total documents (each doc = one vector) |
# MAGIC | **Index size** | Disk/memory footprint — scales linearly with document count |
# MAGIC | **Query latency** | Time from query text to ranked results (typically 15-70ms) |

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

# MAGIC %md
# MAGIC ## Next Steps
# MAGIC
# MAGIC Now that the pipeline is validated, here's how to use it with your real data:
# MAGIC
# MAGIC ### 1. Prepare Your Documents
# MAGIC Load your documents into a Delta table with at minimum: `doc_id` (BIGINT), `text` (STRING), `updated_at` (TIMESTAMP).
# MAGIC You can add any additional metadata columns (title, category, author, etc.) — they'll be preserved and available in search results.
# MAGIC
# MAGIC ### 2. Run the Production Notebooks
# MAGIC Execute in order:
# MAGIC - **`01_generate_embeddings`** — Embeds your documents (supports full rebuild or incremental)
# MAGIC - **`02_build_faiss_index`** — Builds the FAISS index and logs it to MLflow
# MAGIC - **`03_query_vector_search`** — Interactive query interface with widgets
# MAGIC
# MAGIC ### 3. Automate with Databricks Jobs
# MAGIC Set up a scheduled Databricks Job to run notebooks 01 and 02 in incremental mode (e.g., nightly)
# MAGIC so new documents are automatically indexed.
# MAGIC
# MAGIC ### 4. Integrate with Applications
# MAGIC Use the Databricks Jobs REST API to trigger queries programmatically:
# MAGIC ```
# MAGIC POST /api/2.1/jobs/run-now
# MAGIC {"job_id": <id>, "notebook_params": {"query_text": "...", "top_k": "10"}}
# MAGIC ```
# MAGIC
# MAGIC ### 5. Use for RAG (Retrieval-Augmented Generation)
# MAGIC The search results from this pipeline can be fed as context to any LLM to build a
# MAGIC Retrieval-Augmented Generation system — providing grounded, document-backed answers.

# COMMAND ----------

dbutils.notebook.exit("Demo completed successfully.")
