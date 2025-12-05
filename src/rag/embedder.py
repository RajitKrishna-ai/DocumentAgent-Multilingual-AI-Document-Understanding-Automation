"""
embedder.py
-----------
Responsible for:
- Creating embeddings for text chunks for RAG pipeline
- Using sentence-transformers (multilingual, CPU-friendly)
- Caching embeddings to avoid recomputation
- Handling errors gracefully

Integration:
- Receives chunks from pdf_loader.py
- Sends embeddings to vector_store.py
- Can be used by chat_engine.py for retrieval-augmented generation
"""

from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np
import os
import pickle

# ===== CONFIGURATION ===
MODEL_NAME = "BAAI/bge-small-en"  # Multilingual CPU-friendly model
CACHE_DIR = "data/outputs/embeddings_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# ===== Load model once ====
try:
    model = SentenceTransformer(MODEL_NAME)
except Exception as e:
    raise RuntimeError(f"[ERROR] Failed to load embedding model: {e}")


def create_embeddings(text_list: List[str], use_cache: bool = True) -> np.ndarray:
    """
    Create embeddings for a list of texts.

    Args:
        text_list (List[str]): List of strings to embedd
        use_cache (bool): If True, will save/load embeddings from cache

    Returns:
        np.ndarray: Embeddings array
    """
    if not text_list:
        raise ValueError("[ERROR] Empty text_list provided to create_embeddings.")

    cache_file = os.path.join(CACHE_DIR, "embeddings.npy")
    if use_cache and os.path.exists(cache_file):
        try:
            print("[INFO] Loading embeddings from cache...")
            return np.load(cache_file)
        except Exception as e:
            print(f"[WARNING] failed to load cache: {e}. Recomputing embeddings...")

    try:
        embeddings = model.encode(text_list, show_progress_bar=True, device="cpu", convert_to_numpy=True)
        if use_cache:
            np.save(cache_file, embeddings)
        return embeddings
    except Exception as e:
        print(f"[ERROR] Failed to create embeddings: {e}")
        return np.array([])


# ===== Example usage =====
if __name__ == "__main__":
    sample_texts = [
        "Hello, this is a test.",
        "مرحباً هذا اختبار باللغة العربية"
    ]
    try:
        embs = create_embeddings(sample_texts)
        print(f"[INFO] Created embeddings with shape: {embs.shape}")
    except Exception as e:
        print("[ERROR] Embedding creation failed:", e)
