"""
validators.py
-------------
Responsible for:
- Validating extracted entities from documents
- UAE-specific field validation: EID, passport, phone, salary, company, address
- Regex + simple heuristic checks
- Returns structured JSON ready for final output
- Fully modular, can be extended with more rules
"""

import re
from typing import List, Dict

class Validators:
    """
    Validates document fields using regex and heuristics.
    """

    def __init__(self):
        # Precompile common regex patterns for efficiency
        self.eid_pattern = re.compile(r"\b\d{3}-\d{4}-\d{7}-\d\b")
        self.passport_pattern = re.compile(r"\b[A-Z]{1,2}\d{6,7}\b")
        self.phone_pattern = re.compile(r"(\+971|0)?5\d{8}")
        self.salary_pattern = re.compile(r"\b\d{3,7}\s?(AED|درهم)?\b", re.IGNORECASE)

    def validate_entities(self, entities: List[Dict]) -> Dict:
        """
        Validate entities and return structured JSON
        """
        result = {
            "name": None,
            "passport": None,
            "EID": None,
            "phone": None,
            "company": None,
            "salary": None,
            "address": None
        }

        for ent in entities:
            label = ent.get("label", "").lower()
            value = ent.get("entity", "").strip()

            if not value:
                continue

            if "name" in label and not result["name"]:
                result["name"] = value

            elif "passport" in label or self.passport_pattern.match(value):
                result["passport"] = value

            elif "eid" in label or self.eid_pattern.match(value):
                result["EID"] = value

            elif "phone" in label or self.phone_pattern.match(value):
                result["phone"] = value

            elif "company" in label and not result["company"]:
                result["company"] = value

            elif "salary" in label or self.salary_pattern.match(value):
                result["salary"] = value

            elif "address" in label and not result["address"]:
                result["address"] = value

        return result

# ===== Example usage =====
if __name__ == "__main__":
    # Example entities returned from NER
    sample_entities = [
        {"entity": "John Doe", "label": "PER", "score": 0.098},
        {"entity": "N1234567", "label": "PASSPORT", "score": 0.99},
        {"entity": "784-1987-1234567-8", "label": "EID", "score": 0.97},
        {"entity": "+971501234567", "label": "PHONEe", "score": 0.95},
        {"entity": "Microsoft", "label": "ORG", "score": 0.92},
        {"entity": "5000 AED", "label": "SALARY", "score": 0.90},
        {"entity": "Dubai, UAE", "label": "LOC", "score": 0.88}
    ]

    validator = Validators()
    validated_json = validator.validate_entities(sample_entities)
    print("[INFO] Validated JSON Output:")
    print(validated_json)
