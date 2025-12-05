"""
flask_api.py
------------
Production-ready Flask API for DocumentAgent

Endpoints:
1. /extract  - Extract structured JSON from uploaded PDF
2. /chat- I canask questions about the document (RAG + local LLaMA)
"""

from flask import Flask, request, jsonify
from src.agent.agent_core import DocumentAgent
from src.llm.chat_engine import ChatEngine  # ourLLaMA RAG chat module
import os

app = Flask(__name__)

# Initialize central agent for document processing
agent = DocumentAgent()

# Initialize local LLaMA chat engine (RAG)
chat_engine = ChatEngine()

# any emporary folder to store uploaded PDFs
UPLOAD_FOLDER = "./data/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ================== /extract endpoint ==========
@app.route("/extract", methods=["POST"])
def extract_document():
    """
    Extract structured JSON from uploaded PDF
    """
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    pdf_file = request.files["file"]
    if pdf_file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    # Save PDF temporarily
    temp_path = os.path.join(UPLOAD_FOLDER, pdf_file.filename)
    pdf_file.save(temp_path)

    # Process document through DocumentAgent
    try:
        result_json = agent.process_document(temp_path)
    except Exception as e:
        return jsonify({"error": f"Document processing failed: {e}"}), 500

    return jsonify(result_json), 200

# ================== /chat endpoint =========
@app.route("/chat", methods=["POST"])
def chat_document():
    """
    Chat with document using local LLaMA + RAG
    Request JSON: {"file": <PDF>, "query": "<yourquestion>"}
    """
    if "file" not in request.files or "query" not in request.form:
        return jsonify({"error": "Missing file or query"}), 400

    pdf_file = request.files["file"]
    query = request.form["query"]

    # Save PDF temporaril
    temp_path = os.path.join(UPLOAD_FOLDER, pdf_file.filename)
    pdf_file.save(temp_path)

    # Step 1: Extract text from PDF
    try:
        raw_text = agent.ocr.ocr_from_pdf(temp_path)
    except Exception as e:
        return jsonify({"error": f"OCR failed: {e}"}), 500

    # Step 2: Split into chunks & create embeddings (RAG handled inside ChatEngine)
    try:
        answer = chat_engine.ask_question(raw_text, query)
    except Exception as e:
        return jsonify({"error": f"Chat/RAG failed: {e}"}), 500

    return jsonify({"query": query, "answer": answer}), 200

# ================== to run Flask ==================
if __name__ == "__main__":
    # Runs locally, CPU-only, debug for development
    app.run(host="0.0.0.0", port=5000, debug=True)
