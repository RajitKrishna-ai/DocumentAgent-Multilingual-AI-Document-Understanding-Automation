"""
ocr_engine.py
---------
Responsible for:
- Extracting text from scanned PDFs or images
- Preprocessing images to improve OCR accuracy
- Handling multilingual text (English + Arabic)
- Returning clean text ready for RAG pipeline

Integration:
- pdf_loader.py: If PDF is scanned, call `ocr_from_pdf` before chunking
- ner_extractor.py: Send extracted text for NER
- chat_engine.py: Use text chunks in RAG pipeline for LLaMA
"""

import pytesseract
from pytesseract import Output
from pathlib import Path
import cv2
import numpy as np
from typing import List
from pdf2image import convert_from_path  # Convert PDF pages to quick images
import re

# Optional: set tesseract cmd if not in our PATH
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.ex"

def preprocess_image(image: np.ndarray) -> np.ndarray:
    """
    Preprocess image for better OCR results:
    - Convert to grayscale
    - Apply thresholding
    - Denoise image
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Apply adaptive threshold
    thresh = cv2.adaptiveThreshold(gray, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    # Denoising
    denoised = cv2.medianBlur(thresh, 3)
    return denoised

def ocr_from_image(image_path: str) -> str:
    """
    Extract text from a single image.

    Args:
        image_path(str): Path to image file

    Returns:
        str: Extracted text
    """
    img_file = Path(image_path)
    if not img_file.exists():
        raise FileNotFoundError(f"[ERROR] Image not found: {image_path}")
    
    try:
        image = cv2.imread(str(img_file))
        preprocessed = preprocess_image(image)
        text = pytesseract.image_to_string(preprocessed, lang='eng+ara')
        # Clean text
        text = re.sub(r"\s+", " ", text)
        return text.strip()
    except Exception as e:
        print(f"[ERROR] OCR failed forimage {image_path}: {e}")
        return ""

def ocr_from_pdf(pdf_path: str, dpi: int = 300) -> str:
    """
    Extract text from scanned PDF by converting pages to images.

    Args:
        pdf_path (str): Path to PDF file
        dpi (int): Resolution for PDF to image conversion

    Returns:
        str: Combined text from all pages
    """
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"[ERROR] PDF not found: {pdf_path}")
    
    text = ""
    try:
        pages = convert_from_path(str(pdf_file), dpi=dpi)
        for i, page in enumerate(pages):
            # Convert PIL image to numpy array
            img = np.array(page)
            page_text = ocr_from_image_array(img)
            text += page_text + "\n"
    except Exception as e:
        print(f"[ERROR] Failed to OCR PDF {pdf_path}: {e}")
    
    if not text.strip():
        print(f"[WARNING] No text extracted from PDF. Check OCR quality.")
    
    return text.strip()

def ocr_from_image_array(image: np.ndarray) -> str:
    """
    Extract text from a preloaded image array.
    Useful when PDF pages are already converted to images.
    """
    preprocessed = preprocess_image(image)
    try:
        text = pytesseract.image_to_string(preprocessed, lang='eng+ara')
        text = re.sub(r"\s+", " ", text)
        return text.strip()
    except Exception as e:
        print(f"[ERROR] OCR failed on image array: {e}")
        return ""

# ===== Example usage =====
if __name__ == "__main__":
    sample_pdf = "../../data/sample.pdf"  # Adjust path
    try:
        extracted_text = ocr_from_pdf(sample_pdf)
        print(f"[INFO] OCR completed. Text length: {len(extracted_text)}")
        print("[SAMPLE TEXT]:", extracted_text[:500])
    except Exception as e:
        print("[ERROR] OCR pipeline failed here:", e)
