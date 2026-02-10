# Databricks notebook source

# MAGIC %md
# MAGIC # 00 - Setup and Configuration
# MAGIC
# MAGIC This notebook sets up the environment for FAISS-based vector search on Azure Government Databricks.
# MAGIC
# MAGIC **What it does:**
# MAGIC 1. Installs required Python packages (`faiss-cpu`, `sentence-transformers`)
# MAGIC 2. Validates the cluster environment
# MAGIC 3. Creates the DBFS directory structure
# MAGIC 4. Downloads and caches the embedding model
# MAGIC
# MAGIC **Run this once** when setting up a new cluster, or after cluster restart.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Install Dependencies

# COMMAND ----------

# MAGIC %pip install faiss-cpu sentence-transformers --quiet

# COMMAND ----------

# Restart Python interpreter after pip install (required on Databricks)
dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Load Configuration

# COMMAND ----------

# MAGIC %run ../config/settings

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Validate Environment

# COMMAND ----------

import sys

print("Python version:", sys.version)
print()

# Validate core dependencies
validation_results = []

try:
    import faiss
    validation_results.append(("faiss-cpu", faiss.__version__ if hasattr(faiss, '__version__') else "installed", True))
except ImportError as e:
    validation_results.append(("faiss-cpu", str(e), False))

try:
    import sentence_transformers
    validation_results.append(("sentence-transformers", sentence_transformers.__version__, True))
except ImportError as e:
    validation_results.append(("sentence-transformers", str(e), False))

try:
    import torch
    validation_results.append(("torch", torch.__version__, True))
    validation_results.append(("CUDA available", str(torch.cuda.is_available()), True))
except ImportError as e:
    validation_results.append(("torch", str(e), False))

try:
    import numpy as np
    validation_results.append(("numpy", np.__version__, True))
except ImportError as e:
    validation_results.append(("numpy", str(e), False))

try:
    import mlflow
    validation_results.append(("mlflow", mlflow.__version__, True))
except ImportError as e:
    validation_results.append(("mlflow", str(e), False))

try:
    import delta
    validation_results.append(("delta-spark", getattr(delta, '__version__', 'included in runtime'), True))
except Exception:
    validation_results.append(("delta-spark", "included in runtime", True))

print("=" * 50)
print("Dependency Validation")
print("=" * 50)
all_ok = True
for name, version, ok in validation_results:
    status = "OK" if ok else "MISSING"
    print(f"  [{status}] {name}: {version}")
    if not ok:
        all_ok = False
print("=" * 50)

if all_ok:
    print("All dependencies validated successfully.")
else:
    print("WARNING: Some dependencies are missing. Run %pip install above.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Create DBFS Directory Structure

# COMMAND ----------

import os

# Create directories using the local /dbfs/ mount
directories = [
    "/dbfs/mag_vector_search",
    "/dbfs/mag_vector_search/faiss",
    "/dbfs/mag_vector_search/models",
]

for d in directories:
    os.makedirs(d, exist_ok=True)
    print(f"  Directory ready: {d}")

# Verify via DBFS API
display(dbutils.fs.ls("dbfs:/mag_vector_search/"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Pre-download Embedding Model
# MAGIC
# MAGIC Downloads the model to the driver node cache. Subsequent loads (including on workers
# MAGIC via Pandas UDF) will use the cached version, avoiding repeated downloads.

# COMMAND ----------

from sentence_transformers import SentenceTransformer
import numpy as np

print(f"Downloading model: {EMBEDDING_MODEL_NAME}")
model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# Verify with a test encoding
test_embedding = model.encode(["test query"], normalize_embeddings=True)
print(f"Model loaded successfully.")
print(f"  Embedding dimension: {test_embedding.shape[1]}")
print(f"  Expected dimension:  {EMBEDDING_DIMENSION}")
assert test_embedding.shape[1] == EMBEDDING_DIMENSION, (
    f"Dimension mismatch! Model produces {test_embedding.shape[1]} but config says {EMBEDDING_DIMENSION}"
)

# Verify normalization (L2 norm should be ~1.0)
norm = np.linalg.norm(test_embedding[0])
print(f"  L2 norm (should be ~1.0): {norm:.6f}")
assert abs(norm - 1.0) < 0.01, f"Normalization failed: norm={norm}"

print("\nSetup complete. You can now run the pipeline notebooks.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Next Steps
# MAGIC
# MAGIC 1. Run **`01_generate_embeddings`** to create embeddings from your source documents
# MAGIC 2. Run **`02_build_faiss_index`** to build the searchable FAISS index
# MAGIC 3. Run **`03_query_vector_search`** to query the index
# MAGIC
# MAGIC Or run **`04_demo_end_to_end`** for a complete walkthrough with sample data.
