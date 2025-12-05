"""
streamlit_app.p
================
ModernStreamlit UI for DocumentAgent

Features:
- Upload PDF
- Run OCR + NER pipeline
- Display structured JSON output
- Chat with document using local LlaMa
- Safe, CPU-friendly, error-handled
"""

import streamlit as st
import json
from pathlib import Path
import sys
from pathlib import Path

# To add project root to Python path
sys.path.append(str(Path(__file__).parent.parent))


# Import backend modules 
try:
    from src.main import process_pdf_pipeline
except Exception:
    process_pdf_pipeline = None

try:
    from src.llm.chat_engine import chat_with_document
    from src.rag.vector_store import VectorStore
except Exception:
    chat_with_document = None
    VectorStore = None

# Initialize vector _store
vs = None
if VectorStore is not None:
    vs = VectorStore()

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(
    page_title="DocumentAgent",
    layout="wide"
)

st.title("📄 DocumentAgent – AI Document Understanding & Chat")
st.markdown(
    """
    Upload any PDF it could be scanned or digital). Extract entities, view structured JSON, 
    and chat with your document locally using LLaMA.
    """
)

# -----------------------------
# Sidebar
# ---------------------------
st.sidebar.header("Pipeline Controls")
uploaded_file = st.sidebar.file_uploader("Upload PDF", type=["pdf"])

chunk_size = st.sidebar.number_input("Chunk Size", min_value=100, max_value=2000, value=400, step=50)
overlap = st.sidebar.number_input("Chunk Overlap", min_value=10, max_value=500, value=60, step=10)

run_pipeline = st.sidebar.button("Run Pipeline")

# ---------------------------
# Tabs
# -----------------------------
tabs = st.tabs(["Extracted JSON", "Chat with Document"])
json_tab, chat_tab = tabs

# ---------------------------
# Pipeline execution
# ---------------------------
if uploaded_file and run_pipeline:
    st.sidebar.info("Running pipeline... Please wait.")
    try:
        # Save uploaded PDF temporarily
        tmp_dir = Path("data/tmp")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / uploaded_file.name
        with open(tmp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        if process_pdf_pipeline is None:
            st.error("Pipeline backend not available. Check src.main.process_pdf_pipeline.")
            final_json = {}
        else:
            final_json = process_pdf_pipeline(
                pdf_path=str(tmp_path),
                chunk_size=chunk_size,
                overlap=overlap
            )

        st.sidebar.success("Pipeline finished here|")

        # ---------------------------
        # JSON Tab
        # ---------------------------
        with json_tab:
            st.subheader("Extracted JSON")
            st.json(final_json)

            st.subheader("Entities Summary")
            entities = final_json.get("entities", {})
            for k, v in entities.items():
                st.write(f"**{k}:** {v}")

            st.subheader("Chunk Overview")
            chunks = final_json.get("chunks", [])
            st.write(f"Total chunks: {len(chunks)}")
            for c in chunks[:5]:  # show first 5 chunks
                st.write(f"Chunk {c.get('chunk_id')}: {c.get('text_sample')}...")

    except Exception as e:
        st.error(f"Pipeline failed: {e}")

# ---------------------------
# Chat Tab
# ---------------------------
with chat_tab:
    st.subheader("Chat with Document")
    if vs is None or chat_with_document is None:
        st.info("Vector store or LLaMAchat engine not available.")
    else:
        user_query = st.text_input("Enter your question:")
        if st.button("Ask"):
            if not user_query.strip():
                st.warning("Please enter a valid question again.")
            else:
                try:
                    answer = chat_with_document(user_query, vs)
                    st.markdown(f"**Answer:** {answer}")
                except Exception as e:
                    st.error(f"Chat failed: {e}")
