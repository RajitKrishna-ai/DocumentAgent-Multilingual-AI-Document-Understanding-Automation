"""
language_detector.py
--------------------
Lightweight language detection for English + Arabic.
Returns 'en' for English, 'ar' for Arabic, or 'unknown' fo other.
"""

from langdetect import detect, DetectorFactory

# Fix randomness in langdetect
DetectorFactory.seed = 0

class LanguageDetector:
    """
    Simple language detector used by Flask API and NER modules.
    """

    def __init__(self):
        pass

    def detect(self, text: str) -> str:
        """
        Detects language of the input text.
        Returns:
            'en' for English
            'ar' for Arabic
            'unknown' if detection fails
        """
        if not text or not text.strip():
            return "unknown"
        try:
            lang = detect(text)
            if lang.startswith("en"):
                return "en"
            elif lang.startswith("ar"):
                return "ar"
            else:
                return "unknown"
        except Exception:
            return "unknown"


# ===== Example usage =====
if __name__ == "__main__":
    detector = LanguageDetector()
    sample_text = "This is a test"
    print(detector.detect(sample_text))  # Should print 'en'|
