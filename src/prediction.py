"""Common binary scores for sklearn and local DistilBERT artifacts."""

from dataclasses import dataclass
from io import BytesIO

import joblib
import numpy as np
import pandas as pd

from src.training import MODEL_DIR, MODEL_LABELS

HF_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
HF_REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"
MAX_LENGTH = 256
MAX_ROWS = 500
MAX_CHARS = 4000
LABELS = {0: "Negative", 1: "Positive"}


class DistilBert:
    def __init__(self, path):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True,
        ).to("cpu").eval()
        self.columns = [self.model.config.label2id[name] for name in ("NEGATIVE", "POSITIVE")]

    def predict_proba(self, texts):
        import torch

        probabilities = []
        with torch.inference_mode():
            for start in range(0, len(texts), 16):
                tokens = self.tokenizer(
                    texts[start:start + 16], padding=True, truncation=True,
                    max_length=MAX_LENGTH, return_tensors="pt",
                )
                probabilities.append(self.model(**tokens).logits.softmax(dim=-1).numpy()[:, self.columns])
        return np.concatenate(probabilities)


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float


def validate_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter non-empty text.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Limit each text to {MAX_CHARS:,} characters.")
    return text.strip()


def load_model(key, directory=MODEL_DIR):
    if key not in MODEL_LABELS:
        raise ValueError("Choose a known model.")
    path = directory / ("distilbert" if key == "distilbert" else f"{key}.joblib")
    if key == "distilbert":
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError("Place the documented DistilBERT files under models/distilbert.")
        return DistilBert(path)
    if not path.is_file():
        raise FileNotFoundError("Run python -m src.training from the project root.")
    return joblib.load(path)


def predict_texts(model, texts):
    normalized = [validate_text(text) for text in texts]
    if not normalized:
        raise ValueError("Provide at least one text.")
    scores = model.predict_proba(normalized)
    return [Prediction(LABELS[int(row.argmax())], float(row.max())) for row in scores]


def read_upload(contents):
    try:
        data = pd.read_csv(BytesIO(contents), encoding="utf-8-sig", dtype=str, nrows=MAX_ROWS + 1)
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError("Upload a valid UTF-8 CSV with a text column.") from error
    if "text" not in data:
        raise ValueError("The CSV needs a column named text.")
    if data.empty or len(data) > MAX_ROWS:
        raise ValueError(f"Upload between 1 and {MAX_ROWS} data rows.")
    for row, value in enumerate(data["text"], start=2):
        try:
            validate_text(value)
        except ValueError as error:
            raise ValueError(f"CSV row {row}: {error}") from error
    return data[["text"]]


def predict_upload(model, data):
    predictions = predict_texts(model, data["text"].tolist())
    return data.assign(
        sentiment=[item.label for item in predictions],
        confidence=[item.confidence for item in predictions],
    )


def csv_export(data):
    """Keep review text inert when an export is opened in a spreadsheet."""
    def escape_formula(text):
        return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text

    return data.assign(text=data["text"].map(escape_formula)).to_csv(index=False)
