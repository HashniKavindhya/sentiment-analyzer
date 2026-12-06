"""Fit and save reproducible training-only sklearn pipelines."""

import joblib
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from src.preprocessing import ROOT, SEED, TOKEN_PATTERN, clean_text, make_splits, read_dataset

MODEL_DIR = ROOT / "models"
MODEL_LABELS = {
    "bow_nb": "Bag of Words / Naive Bayes",
    "tfidf_nb": "TF-IDF / Naive Bayes",
    "tfidf_lr": "TF-IDF / Logistic Regression",
    "distilbert": "DistilBERT / SST-2 (pretrained)",
}
DEFAULT_MODEL = "tfidf_lr"
VECTOR_OPTIONS = {
    "preprocessor": clean_text, "token_pattern": TOKEN_PATTERN, "lowercase": False,
}


def build_pipelines():
    return {
        "bow_nb": make_pipeline(CountVectorizer(**VECTOR_OPTIONS), MultinomialNB()),
        "tfidf_nb": make_pipeline(TfidfVectorizer(**VECTOR_OPTIONS), MultinomialNB()),
        "tfidf_lr": make_pipeline(
            TfidfVectorizer(**VECTOR_OPTIONS, ngram_range=(1, 2)),
            LogisticRegression(max_iter=1000, random_state=SEED),
        ),
    }


def train_pipelines(training_rows):
    models = build_pipelines()
    for model in models.values():
        model.fit(training_rows["text"], training_rows["label"])
    return models


def main():
    splits = make_splits(read_dataset())
    MODEL_DIR.mkdir(exist_ok=True)
    for key, model in train_pipelines(splits["train"]).items():
        joblib.dump(model, MODEL_DIR / f"{key}.joblib")
    print("Saved 3 pipelines. Partition sizes:", {key: len(rows) for key, rows in splits.items()})


if __name__ == "__main__":
    main()
