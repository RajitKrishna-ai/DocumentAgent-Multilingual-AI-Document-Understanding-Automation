"""
ner_extractor.py
=================
Responsible for:
- Extracting structured entities from text using multilingual NER
- Supports English + Arabic
- Returns structured JSON for DocumentAgent pipeline

Integration:
- Receives text or chunks from pdf_loader.py / OCR
- Output can be stored, validated, or sent to chat_engine.py / RAG
"""

from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from typing import List, Dict
import re

# ===== CONFIGURATION =====
MODEL_NAME = "Davlan/xlm-roberta-large-ner-hrl"  # Multilingual NER model

# Load tokenizer and model
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
    ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
except Exception as e:
    raise RuntimeError(f"[ERROR] Failed to loadNER model: {e}")

# ===== ENTITY EXTRACTION FUNCTION =====
def extract_entities(text: str) -> Dict:
    """
    Extract key entities from text.

    Args:
        text (str): Input text

    Returns:
        Dict: Extracted entities
    """
    if not text or not text.strip():
        return {}

    entities = {}
    try:
        ner_results = ner_pipeline(text)
        # Example mapping: customize based on fields
        for res in ner_results:
            label = res["entity_group"]
            value = res["word"]

            # Map to target keys
            if label in ["PER"]:  # person
                entities["name"] = value
            elif label in ["ORG"]:  # Organization
                entities["company"] = value
            elif label in ["LOC"]:  # Location
                entities["address"] = value
            elif label in ["MISC"]:  # Miscellaneous, can include uae EID / passport
                # Example: regex checks for numbers
                if re.match(r"\d{3,}", value):
                    if "passport" not in entities:
                        entities["passport"] = value
            # You can extend mapping for salary, phone, uae EID, Emirates ID, etc.

    except Exception as e:
        print(f"[ERROR] NER extraction failed: {e}")

    return entities


# ===== Example usage ====
if __name__ == "__main__":
    sample_text = """
    Name: Rajit Radha Krishna
    Company: OpenaI
    Salary: 15000AED
    Passport: A1234567
    Emirates ID: 784-1987-1234567-1
    Address: Dubai, UAE
    """
    extracted = extract_entities(sample_text)
    print("[INFO] Extracted Entities:", extracted)
