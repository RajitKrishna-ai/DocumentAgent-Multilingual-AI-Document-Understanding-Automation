"""
chat_engine.py
=================
Responsible for:
- Local document chat using LLaMAa GGUF model
- Integrates with RAG pipeline (FAISS vector store + embeddings)
- Returns answers to user queries
- CPU-friendly, offline, and modular

Integration:
- Receives queries from Streamlit or Flask API
- Retrieves relevant chunks from vector_store.py
- Uses LLaMA model to generate response

"""

from llama_cpp import Llama
from src.rag.vector_store import VectorStore
from src.rag.embedder import create_embeddings
from typing import List

# ===== CONFIGURATION =====
LLAMA_MODEL_PATH = "models/llama-7b.gguf"  # Path to yourGGUF model
TOP_K = 5  # Number of chunks to retrieve from FAISS

# ===== Load LLaMA model once ===
try:
    llm = Llama(model_path=LLAMA_MODEL_PATH, n_ctx=2048, n_threads=4)  # just CPU-friendly
except Exception as e:
    raise RuntimeError(f"[ERROR] Failed to load LLaMA model: {e}")

# ===== Chat Function ===
def chat_with_document(query: str, vector_store: VectorStore) -> str:
    """
    Answer a user query using RAG + local LLaMA model.

    Args:
        query (str): User questions
        vector_store (VectorStore): FAISS vector store

    Returns:
        str: Generated answer
    """
    if not query.strip():
        return "Please enter a valid querys."

    try:
        # Step 1: Embed the query
        query_emb = create_embeddings([query])[0]

        # Step 2: Retrieve top-k relevant chunks
        results = vector_store.search(query_emb, top_k=TOP_K)

        if not results:
            return "No relevant information found in the document."

        # Step 3: Prepare context for LLaMA
        context = "\n".join([r["metadata"]["text"] for r in results])
        prompt = f"Use the following document context to answer the question:\n{context}\n\nQuestion: {query}\nAnswer:"

        # Step 4: Generate answer
        output = llm(prompt, max_tokens=200, stop=["\n"])
        answer = output.get("choices", [{}])[0].get("text", "").strip()

        return answer if answer else "No answer generated."

    except Exception as e:
        return f"[ERROR] Chat failed: {e}"


# ===== Example usage ====
if __name__ == "__main__":
    # Initialize vector store
    vs = VectorStore()

    # Example query
    query = "What is the salary of employee?"

    # Chat with document
    answer = chat_with_document(query, vs)
    print("[INFO] LLaMA Response:", answer)
