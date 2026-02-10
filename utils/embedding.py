# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # Embedding Utilities
# MAGIC Helper functions for generating text embeddings using sentence-transformers.
# MAGIC Import via `%run ../utils/embedding` from notebooks.

# COMMAND ----------

import pandas as pd
import numpy as np
from typing import List, Optional


def get_embedding_model(model_name: str):
    """
    Load a sentence-transformers model. Caches on the worker node after first load.

    Args:
        model_name: Hugging Face model identifier

    Returns:
        SentenceTransformer model instance
    """
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def create_embedding_udf(model_name: str, batch_size: int = 64):
    """
    Create a Pandas UDF that generates embeddings distributed across Spark workers.

    Args:
        model_name: Hugging Face model identifier
        batch_size: Batch size for encoding

    Returns:
        A Pandas UDF that takes a string Series and returns array<float> Series
    """
    from pyspark.sql.functions import pandas_udf

    @pandas_udf("array<float>")
    def generate_embeddings(texts: pd.Series) -> pd.Series:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)

        # Replace nulls/empty strings with a placeholder to avoid errors
        clean_texts = texts.fillna("").astype(str).tolist()

        embeddings = model.encode(
            clean_texts,
            batch_size=batch_size,
            normalize_embeddings=True,  # L2 normalize for cosine similarity via IP
            show_progress_bar=False,
        )

        return pd.Series(embeddings.tolist())

    return generate_embeddings


def encode_single_query(query_text: str, model_name: str) -> np.ndarray:
    """
    Encode a single query string into a normalized embedding vector.
    Used for query-time embedding generation on the driver node.

    Args:
        query_text: The search query
        model_name: Hugging Face model identifier

    Returns:
        Normalized embedding vector as np.ndarray of shape (1, dimension)
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    embedding = model.encode(
        [query_text],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embedding.astype(np.float32)

# COMMAND ----------

print("Embedding utilities loaded successfully.")
