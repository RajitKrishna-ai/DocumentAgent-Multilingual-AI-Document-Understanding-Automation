"""
pdf_loader.py
==---===-----
Responsible for:
- Taking raw text (from OCR or PDF)
- Splitting text into chunks for RAG
- Handling multilingual text (Arabic + English)
- Returning structured chunks with IDs
- Integration with embedder.py and vector_store.py

Integration:
- OCR module: Call ocr_engine.py to get text from scanned PDFs
- NER module: Chunks can be sent to ner_extractor.py
- RAG module: Chunks are passed to embedder and vector_store for embeddings
"""

from typing import List, Dict
import re

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[Dict]:
    """
    Split text into overlapping chunks for RAG processing.

    Args:
        text (str): Full text for split
        chunk_size (int): Max words per chunk
        overlap (int): Number of overlapping words between chunks

    Returns:
        List[Dict]: List of {"chunk_id": int, "text": str}
    """
    if not text or not text.strip():
        raise ValueError("[ERROR] Empty text provided for chunking.")

    # Clean text: remove extra spaces, tabs, newlines
    text = re.sub(r"\s+", " ", text).strip()
    
    words = text.split()
    chunks = []
    start = 0
    chunk_id = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end])
        chunks.append({"chunk_id": chunk_id, "text": chunk_text})
        chunk_id += 1
        start += chunk_size - overlap  # start with overlap

    return chunks


# ===== Example usage =====
if __name__ == "__main__":
    from src.ocr.ocr_engine import ocr_from_pdf

    sample_pdf = "../../data/sample.pdf"  # adjust path only if needed
    try:
        # Step 1: Extract text using OCR
        text = ocr_from_pdf(sample_pdf)
        print(f"[INFO] OCR text length: {len(text)}")

        # Step 2: Chunk text for RAG
        chunks = chunk_text(text, chunk_size=300, overlap=50)
        print(f"[INFO] Total chunks created: {len(chunks)}")
        print("[SAMPLE CHUNK]:", chunks[0])

    except Exception as e:
        print("[ERROR] PDF Loader pipeline failed:", e)
