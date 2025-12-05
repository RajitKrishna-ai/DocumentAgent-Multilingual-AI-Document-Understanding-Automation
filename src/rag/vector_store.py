"""
vector_store.py
===========
Responsible for:
- Managing FAISS vector store for embeddings
- Adding, searching, updating, deleting embeddings
- CPU-optimized for production
Integration:
- Receives embeddings from embedder.py
- Receives text chunks from pdf_loader.py
- Provides top-k relevant chunks for chat_engine.py (LLaMA)
"""
import os
import faiss
import numpy as np
import pickle
import os
from typing import List, Dict

# ===== CONFIGURATION ====
INDEX_FILE = "data/outputs/faiss_index.idx"
META_FILE = "data/outputs/faiss_meta.pkl"

class VectorStore:
    """
    Simple FAISS-based vector store for RAG pipelines.
    """

    def __init__(self, embedding_dim: int = 768):
        """
        Initialize Faiss index and metadata storage
        """
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatL2(self.embedding_dim)  # L2 distance, CPU
        self.metadata = []  # List of dicts corresponding to each and every embedding

        # Load existing index if available
        if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
            try:
                self.index = faiss.read_index(INDEX_FILE)
                with open(META_FILE, "rb") as f:
                    self.metadata = pickle.load(f)
                print("[INFO] FAISS index loaded from disk.")
            except Exception as e:
                print(f"[WARNING] Failed to load existing FAISS index: {e}. Creating new index.")

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Dict]):
        """
        Add embedding and their metadata to the index.

        Args:
            embeddings (np.ndarray): 2D array of embeddings
            metadatas (List[Dict]): List of metadata dicts corresponding to embeddings
        """
        if embeddings.shape[0] != len(metadatas):
            raise ValueError("[ERROR] Number of embeddings and metadata entries must match.")
        self.index.add(embeddings.astype(np.float32))
        self.metadata.extend(metadatas)
        print(f"[INFO] Added {len(embeddings)} embeddings to vector store.")

        # Save to disk
        self._save_index()

    def search(self, query_emb: np.ndarray, top_k: int = 5) -> List[Dict]:
        """
        Search for top-k most similar embeddings.

        Args:
            query_emb (np.ndarray): 1D or 2D array of query embedding
            top_k (int): Number of results to return

        Returns:
            List[Dict]: List of top-k metadata with scores
        """
        if query_emb.ndim == 1:
            query_emb = query_emb.reshape(1, -1)
        D, I = self.index.search(query_emb.astype(np.float32), top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < len(self.metadata):
                results.append({"metadata": self.metadata[idx], "score": float(score)})
        return results

    def delete_all(self):
        """
        Delete all embeddings and metadata.
        """
        self.index.reset()
        self.metadata = []
        print("[INFO] Cleared FAISS vector store.")
        self._save_index()

    def _save_index(self):
        """
        Save index and metadata to disk
        """
        try:
            faiss.write_index(self.index, INDEX_FILE)
            with open(META_FILE, "wb") as f:
                pickle.dump(self.metadata, f)
            print("[INFO] FAISS index and metadata saved to disk.")
        except Exception as e:
            print(f"[ERROR] Failed to save FAISS index: {e}")


# ===== Example usage =====
if __name__ == "__main__":
    from src.rag.embedder import create_embeddings

    sample_texts = [
        "This is a test document.",
        "مرحباً هذا اختبار باللغة العربية"
    ]

    # Step 1: Create now embeddings
    embeddings = create_embeddings(sample_texts)

    # Step 2: Prepare metadata
    metadatas = [{"chunk_id": i, "text": t} for i, t in enumerate(sample_texts)]

    # Step 3: Initialize vector store
    vs = VectorStore(embedding_dim=embeddings.shape[1])

    # Step 4: Add embeddings
    vs.add_embeddings(embeddings, metadatas)

    # Step 5: Query top 1 result
    results = vs.search(embeddings[0], top_k=1)
    print("[INFO] Search results:", results)

    # Step 6: Clear vector store (its optional)
    # vs.delete_all()
