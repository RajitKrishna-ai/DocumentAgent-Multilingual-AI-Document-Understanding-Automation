"""
main.py
=======
Orchestrator for DocumentAgent.

Responsibilities:
- Accept a PDF path
- Extract text (try direct PDF text first, fallback to OCR for scanned PDFs)
- Chunk the extracted text for RAG
- Run multilingual NER on chunks to extract entities
- Create embeddings for chunks and save to FAISS vector store
- Return a final structured JSON containing:
    - document metadata
    - extracted entities
    - chunk metadata (chunk_id, text, sample)
    - vector-store status
- Provide simple CLI for quick testing

Notes:
- This script assumes the following modules exist under src/:
    src.ocr.ocr_engine     -> ocr_from_pdf(.)
    src.rag.pdf_loader      -> chunk_text(.)
    src.nlp.ner_extractor  -> extract_entities(.)
    src.rag.embedder        -> create_embeddings(.)
    src.rag.vector_store    -> VectorStore
- If utils.validators is not yet implemented, minimal inline validation is used.
- Designed for CPU-only execution and local models.
"""

import json
import os
import argparse
from pathlib import Path
from typing import List, Dict, Any

# Import pipeline modules (these files was created earlier)
try:
    # OCR
    from src.ocr.ocr_engine import ocr_from_pdf, ocr_from_image, ocr_from_image_array
except Exception:
    # Graceful fallback if module are not present
    ocr_from_pdf = None
    ocr_from_image = None
    ocr_from_image_array = None

try:
    # Chunker
    from src.rag.pdf_loader import chunk_text
except Exception:
    chunk_text = None

try:
    # NER
    from src.nlp.ner_extractor import extract_entities
except Exception:
    extract_entities = None

try:
    # Embeddings
    from src.rag.embedder import create_embeddings
except Exception:
    create_embeddings = None

try:
    # Vector store
    from src.rag.vector_store import VectorStore
except Exception:
    VectorStore = None

# (Optional) validators module - use only if present, otherwise, fallback to simple checks
try:
    from src.utils.validators import validate_fields  # expected to return dict of validations
except Exception:
    validate_fields = None


# ---------------------------
# Helper / Utility functions
# ---------------------------
def read_pdf_text_direct(pdf_path: str) -> str:
    """
    Try to read text from the PDF using direct PDF extraction(pypdf).
    Returns empty string if no text found (indicating likely scanned PDF).
    """
    from pypdf import PdfReader

    p = Path(pdf_path)
    if not p.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    text = ""
    try:
        reader = PdfReader(str(p))
        for page in reader.pages:
            page_t = page.extract_text()
            if page_t:
                text += page_t + "\n"
    except Exception as e:
        print(f"[WARN] direct PDF text extraction failed: {e}")
    return text.strip()


def choose_text_extraction(pdf_path: str) -> str:
    """
    Try direct PDF extraction first. If that gives no text, try OCR.
    """
    # 1) Try direct extraction
    direct_text = ""
    try:
        direct_text = read_pdf_text_direct(pdf_path)
    except FileNotFoundError:
        raise
    except Exception as e:
        print(f"[WARN] read_pdf_text_direct error: {e}")

    if direct_text and len(direct_text) > 50:
        print("[INFO] Direct text extraction succeeded (non-empty). Using that text.")
        return direct_text

    # 2) Fallback to OCR (if available)
    if ocr_from_pdf is None:
        print("[WARN] No OCR module available. Returning whatever direct extraction produced (may be empty).")
        return direct_text
    print("[INFO] Falling back to OCR for scanned pages...")
    try:
        ocr_text = ocr_from_pdf(pdf_path)
        if ocr_text and len(ocr_text) > 10:
            return ocr_text
        else:
            print("[WARN] OCR returned empty or very short text.")
            return ocr_text or direct_text
    except Exception as e:
        print(f"[ERROR] OCR failed: {e}")
        return direct_text


def aggregate_entities(chunk_entities: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate entity dictionaries from multiple chunks into a single structured object.
    Simple rules:
      - For single-valued fields(name, passport,etc ), prefer the most frequent non-empty value
      - For lists (addresses), aggregate unique occurrences
    """
    agg = {}
    counts = {}

    for ent in chunk_entities:
        if not isinstance(ent, dict):
            continue
        for k, v in ent.items():
            if not v:
                continue
            # normalize simple strings
            val = str(v).strip()
            if not val:
                continue
            if k not in agg:
                agg[k] = []
                counts[k] = {}
            if val not in counts[k]:
                counts[k][val] = 0
            counts[k][val] += 1
            if val not in agg[k]:
                agg[k].append(val)

    # For single-value fields, pick most frequent
    final = {}
    for k, vals in agg.items():
        if k in ("address", "notes", "companies"):  # keep lists
            final[k] = vals
        else:
            # choose most frequent value
            freq_map = counts[k]
            chosen = max(freq_map.items(), key=lambda x: x[1])[0]
            final[k] = chosen

    return final


def build_final_json(pdf_path: str,
                     chunks: List[Dict],
                     aggregated_entities: Dict[str, Any],
                     vector_store_info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Consolidate pipeline outputs into a single JSON object for downstream use/UI.
    """
    return {
        "document": {
            "path": str(pdf_path),
            "num_chunks": len(chunks),
        },
        "entities": aggregated_entities,
        "chunks": [
            {
                "chunk_id": c.get("chunk_id"),
                "text_sample": (c.get("text") or "")[:300],
                "full_text": c.get("text"),
            }
            for c in chunks
        ],
        "vector_store": vector_store_info
    }


# ---------------------------
# Core pipeline function(vvery Important)
# ---------------------------
def process_pdf_pipeline(pdf_path: str,
                         chunk_size: int = 400,
                         overlap: int = 60,
                         embedding_cache: bool = True,
                         top_k_for_debug: int = 3) -> Dict[str, Any]:
    """
    The main orchestration function. Returns structured JSON with outputs.

    Steps:
    1. Extract text (direct PDF -> fallback OCR)
    2. Chunk text for RAG
    3. Run NER on chunks (if available)
    4. Create embeddings and store in FAISS
    5. Save index & metadata automatically (vector_store implementation handles this)
    6. Return structured JSON
    """

    # 1) Basic checks
    p = Path(pdf_path)
    if not p.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # 1) Text extraction
    print("[STEP 1] Extracting text from PDF...")
    text = choose_text_extraction(pdf_path)
    if not text or len(text.strip()) < 10:
        print("[WARN] Extracted text is empty or too short. Aborting pipeline with current data.")
        chunks = []
    else:
        # 2) Chunking
        if chunk_text is None:
            raise RuntimeError("[ERROR] chunk_text function not available. Please ensure src.rag.pdf_loader exists.")
        print("[STEP 2] Chunking text for RAG...")
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        print(f"[INFO] Created {len(chunks)} chunks.")

    # 3) NER over chunks
    chunk_entities = []
    if extract_entities is None:
        print("[WARN] NER module not available. Skipping entity extraction.")
    else:
        print("[STEP 3] Running NER on chunks...")
        for c in chunks:
            try:
                ent = extract_entities(c["text"])
                chunk_entities.append(ent or {})
            except Exception as e:
                print(f"[WARN] NER failed for chunk {c.get('chunk_id')}: {e}")
                chunk_entities.append({})

    # 4) Aggregate entities
    print("[STEP 4] Aggregating entities...")
    aggregated_entities = aggregate_entities(chunk_entities)

    # Optional: run validators if its  available
    if validate_fields is not None:
        try:
            print("[INFO] Running validators on extracted entities...")
            validation_results = validate_fields(aggregated_entities)
            aggregated_entities["_validation"] = validation_results
        except Exception as e:
            print(f"[WARN] Validators failed: {e}")

    # 5) Embeddings + FAISS
    vector_store_info = {"status": "not_initialized"}
    if create_embeddings is None or VectorStore is None:
        print("[WARN] Embeddings or VectorStore module missing. Skipping embeddings/FAISS populate.")
    else:
        try:
            print("[STEP 5] Creating embeddings for chunks...")
            texts = [c["text"] for c in chunks]
            if texts:
                embeddings = create_embeddings(texts, use_cache=embedding_cache)
                if embeddings is None or embeddings.size == 0:
                    print("[ERROR] Embeddings creation returned empty array.")
                else:
                    # initialize vector store with appropriate dim
                    emb_dim = int(embeddings.shape[1])
                    vs = VectorStore(embedding_dim=emb_dim)
                    # Prepare metadata for each chunk: keep chunk_id and text
                    metadatas = [{"chunk_id": c["chunk_id"], "text": c["text"]} for c in chunks]
                    print("[INFO] Adding embeddings to FAISS vector store..")
                    vs.add_embeddings(embeddings, metadatas)
                    vector_store_info = {"status": "ok", "n_vectors": len(vs.metadata)}
                    # Debug search: test retrieving top-k for first chunk (smoke test)
                    try:
                        print("[INFO] Performing a smoke-search test on vector store..")
                        query_emb = create_embeddings([texts[0]], use_cache=False)[0]
                        results = vs.search(query_emb, top_k=top_k_for_debug)
                        vector_store_info["sample_search"] = results
                    except Exception as e:
                        print(f"[WARN] Vector store smoke-search failed: {e}")
            else:
                print("[WARN] No texts available for embedding.")
        except Exception as e:
            print(f"[ERROR] Embedding / VectorStore step failed: {e}")

    # 6) Build final JSON
    final_json = build_final_json(pdf_path, chunks, aggregated_entities, vector_store_info)

    # 7) Save JSON to disk for review
    out_dir = Path("data/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    outfile = out_dir / (p.stem + "_document_agent_output.json")
    try:
        with open(outfile, "w", encoding="utf-8") as f:
            json.dump(final_json, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Final JSON written to: {outfile}")
        final_json["_saved_path"] = str(outfile)
    except Exception as e:
        print(f"[WARN] Failed to write output JSON: {e}")

    return final_json


# -----------------------
# CLI entrypoint
# ------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="DocumentAgent main pipeline runner")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file to process")
    parser.add_argument("--chunk_size", type=int, default=400, help="Chunk size in words")
    parser.add_argument("--overlap", type=int, default=60, help="Chunk overlap in words")
    parser.add_argument("--no_cache", action="store_true", help="Disable embedding cache")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        out = process_pdf_pipeline(
            pdf_path=args.pdf,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            embedding_cache=not args.no_cache
        )
        print(json.dumps(out, ensure_ascii=False, indent=2)[:2000])  # print head of result
        print("[DONE] Pipeline finished.")
    except Exception as e:
        print(f"[FATAL] Pipeline failed: {e}")
