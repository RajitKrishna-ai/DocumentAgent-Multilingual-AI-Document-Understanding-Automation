"""
agent_core.py
----------
Responsible for:
- Orchestrating the full document processing pipeline
- Integrating OCR, Language Detection, NER, and Validators
- Producing a final structured JSON
- Handling missing fields and simple reasoning
- Ready for Streamlit, Flask, or RAG integration
"""

from typing import Dict, List
from src.ocr.ocr_engine import OCRExtractor
from src.nlp.language_detector import LanguageDetector
from src.nlp.ner_extractor import NERExtractor
from src.utils.validators import Validators

class DocumentAgent:
    """
    Central class for processing documents end-toend.
    """
    def __init__(self):
        # Initialize all sub-modules
        self.ocr = OCRExtractor()
        self.lang_detector = LanguageDetector()
        self.ner = NERExtractor()
        self.validators = Validators()
        print("[INFO] DocumentAgent initialized successfully||")

    def process_document(self, pdf_path: str) -> Dict:
        """
        Main function to process a PDF document.
        
        Steps:
        1. Extract text using OCR
        2. Detect language
        3. Extract entities using NER
        4. Validate fields
        5. Apply simple reasoning / to fill missing fields
        6. Return final structured JSON
        """
        # 1. OCR extraction
        print(f"[INFO] Running OCR on: {pdf_path}")
        raw_text = self.ocr.ocr_from_pdf(pdf_path)
        if not raw_text.strip():
            print("[WARNING] OCR returned empty text")
        
        # 2. Language detection
        language = self.lang_detector.detect_language(raw_text)
        print(f"[INFO] Detected language: {language}")

        # 3. NER extraction
        entities = self.ner.extract_entities(raw_text)
        if not entities:
            print("[WARNING] No entities detected by NER")
        
        # 4. Validation of entities
        validated_entities = self.validators.validate_entities(entities)
        
        # 5. Simple reasoning / to fill missing fields
        final_json = self._fill_missing_fields(validated_entities)

        print("[INFO] Document processed successfully")
        return final_json

    def _fill_missing_fields(self, data: Dict) -> Dict:
        """
        Placeholder for simple reasoning or AI-based corrections.
        For ex:
        - If phone ia missing but email present, infer country code
        - If company missing but salary present, try heuristics
        Currently returns data as-is, can be extended.
        """
        # TODO: Extend with reasoning  LLaMA corrections
        return data

# ===== Example usage =====
if __name__ == "__main__":
    sample_pdf = "../../data/sample.pdf" # Ajust path
    agent = DocumentAgent()
    result = agent.process_document(sample_pdf)
    print("[INFO] Final JSON Output:")
    print(result)
