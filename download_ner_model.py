from transformers import AutoTokenizer, AutoModelForTokenClassification

# Model you want to download
MODEL_NAME = "xlm-roberta-base"

# Local folder to save model for offline use
SAVE_DIR = "models/ner-model"

# Download and save tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.save_pretrained(SAVE_DIR)

model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
model.save_pretrained(SAVE_DIR)

print(f"[INFO] Model saved locally at {SAVE_DIR}")
