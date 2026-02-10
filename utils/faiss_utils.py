# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # FAISS Utilities
# MAGIC Helper functions for building, updating, persisting, and querying FAISS indexes.
# MAGIC Import via `%run ../utils/faiss_utils` from notebooks.

# COMMAND ----------

import numpy as np
import json
import os
from datetime import datetime
from typing import Dict, Optional, Tuple


def build_index(
    vectors: np.ndarray,
    ids: np.ndarray,
    dimension: int,
    ivf_threshold: int = 100_000,
    pq_threshold: int = 1_000_000,
    ivf_nlist: Optional[int] = None,
    pq_m: int = 48,
    pq_nbits: int = 8,
) -> "faiss.Index":
    """
    Build a FAISS index with automatic type selection based on dataset size.

    - < ivf_threshold:  IndexFlatIP (exact search)
    - < pq_threshold:   IndexIVFFlat (approximate, inverted file)
    - >= pq_threshold:  IndexIVFPQ (approximate, compressed)

    Vectors must be L2-normalized before calling this function.

    Args:
        vectors: np.ndarray of shape (n, dimension), float32, L2-normalized
        ids: np.ndarray of shape (n,), int64
        dimension: Embedding dimension
        ivf_threshold: Switch to IVF above this count
        pq_threshold: Switch to IVFPQ above this count
        ivf_nlist: Number of Voronoi cells (auto if None)
        pq_m: PQ sub-quantizers
        pq_nbits: PQ bits per code

    Returns:
        Trained and populated FAISS index
    """
    import faiss

    n_vectors = len(vectors)

    if n_vectors < ivf_threshold:
        # Exact search — no training needed
        print(f"Building IndexFlatIP (exact) for {n_vectors:,} vectors, dim={dimension}")
        base_index = faiss.IndexFlatIP(dimension)
        index = faiss.IndexIDMap(base_index)
        index.add_with_ids(vectors, ids)
        index_type = "flat"

    elif n_vectors < pq_threshold:
        # Approximate search with inverted file
        nlist = ivf_nlist or max(int(np.sqrt(n_vectors)), 16)
        print(f"Building IndexIVFFlat (approximate) for {n_vectors:,} vectors, "
              f"dim={dimension}, nlist={nlist}")
        quantizer = faiss.IndexFlatIP(dimension)
        index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)

        # Train on sample
        train_size = min(n_vectors, max(nlist * 40, 100_000))
        sample_idx = np.random.choice(n_vectors, train_size, replace=False)
        print(f"Training on {train_size:,} sample vectors...")
        index.train(vectors[sample_idx])

        # Add all vectors with IDs — IVFFlat supports add_with_ids natively
        index.add_with_ids(vectors, ids)
        index_type = "ivf_flat"

    else:
        # Compressed approximate search
        nlist = ivf_nlist or max(int(np.sqrt(n_vectors)), 64)
        print(f"Building IndexIVFPQ (compressed) for {n_vectors:,} vectors, "
              f"dim={dimension}, nlist={nlist}, m={pq_m}, nbits={pq_nbits}")
        quantizer = faiss.IndexFlatIP(dimension)
        index = faiss.IndexIVFPQ(quantizer, dimension, nlist, pq_m, pq_nbits,
                                 faiss.METRIC_INNER_PRODUCT)

        train_size = min(n_vectors, max(nlist * 40, 200_000))
        sample_idx = np.random.choice(n_vectors, train_size, replace=False)
        print(f"Training on {train_size:,} sample vectors...")
        index.train(vectors[sample_idx])

        index.add_with_ids(vectors, ids)
        index_type = "ivf_pq"

    print(f"Index built: type={index_type}, total vectors={index.ntotal:,}")
    return index


def save_index(
    index: "faiss.Index",
    index_path: str,
    metadata_path: str,
    extra_metadata: Optional[Dict] = None,
) -> Dict:
    """
    Persist a FAISS index to disk and write accompanying metadata JSON.

    Args:
        index: FAISS index to save
        index_path: Path to write the .faiss file (use /dbfs/ prefix)
        metadata_path: Path to write the metadata JSON
        extra_metadata: Additional metadata to include

    Returns:
        Metadata dict
    """
    import faiss

    os.makedirs(os.path.dirname(index_path), exist_ok=True)

    faiss.write_index(index, index_path)
    file_size_mb = os.path.getsize(index_path) / (1024 * 1024)

    metadata = {
        "index_path": index_path,
        "n_vectors": int(index.ntotal),
        "file_size_mb": round(file_size_mb, 2),
        "built_at": datetime.utcnow().isoformat() + "Z",
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Index saved: {index_path} ({file_size_mb:.1f} MB, {index.ntotal:,} vectors)")
    return metadata


def load_index(index_path: str) -> "faiss.Index":
    """
    Load a FAISS index from disk.

    Args:
        index_path: Path to the .faiss file (use /dbfs/ prefix)

    Returns:
        FAISS index
    """
    import faiss

    if not os.path.exists(index_path):
        raise FileNotFoundError(f"FAISS index not found at: {index_path}")

    index = faiss.read_index(index_path)
    print(f"Index loaded: {index_path} ({index.ntotal:,} vectors)")
    return index


def search_index(
    index: "faiss.Index",
    query_vectors: np.ndarray,
    top_k: int = 10,
    nprobe: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Search the FAISS index for nearest neighbors.

    Args:
        index: FAISS index
        query_vectors: np.ndarray of shape (n_queries, dimension), float32, L2-normalized
        top_k: Number of results per query
        nprobe: Number of cells to probe (for IVF indexes)

    Returns:
        Tuple of (distances, ids), each of shape (n_queries, top_k)
    """
    import faiss

    # Set nprobe for IVF indexes (no-op for flat indexes)
    if hasattr(index, "nprobe"):
        index.nprobe = nprobe

    distances, ids = index.search(query_vectors, top_k)
    return distances, ids


def incremental_update(
    index: "faiss.Index",
    new_vectors: np.ndarray,
    new_ids: np.ndarray,
    remove_ids: Optional[np.ndarray] = None,
) -> int:
    """
    Incrementally update a FAISS index by removing old and adding new vectors.

    Args:
        index: Existing FAISS index (must support remove_ids, e.g., IndexIDMap)
        new_vectors: New vectors to add, float32, L2-normalized
        new_ids: IDs for the new vectors, int64
        remove_ids: IDs to remove before adding (optional)

    Returns:
        Number of vectors added
    """
    import faiss

    if remove_ids is not None and len(remove_ids) > 0:
        # Remove existing vectors that will be replaced
        id_selector = faiss.IDSelectorBatch(remove_ids.astype(np.int64))
        n_removed = index.remove_ids(id_selector)
        print(f"Removed {n_removed} vectors from index")

    index.add_with_ids(new_vectors, new_ids)
    print(f"Added {len(new_ids):,} vectors to index (total: {index.ntotal:,})")
    return len(new_ids)

# COMMAND ----------

print("FAISS utilities loaded successfully.")
