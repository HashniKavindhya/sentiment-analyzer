"""Measure every classifier on the same held-out examples."""

import argparse
import json
import time

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.prediction import load_model
from src.preprocessing import deduplicate, make_splits, read_dataset
from src.training import MODEL_DIR, MODEL_LABELS


def evaluate(model, rows):
    texts = rows["text"].tolist()
    actual = rows["label"].to_numpy()
    model.predict_proba(texts[:1])
    start = time.perf_counter()
    predictions = model.predict_proba(texts).argmax(axis=1)
    elapsed = time.perf_counter() - start
    report = classification_report(
        actual, predictions, labels=[0, 1], target_names=["Negative", "Positive"],
        output_dict=True, zero_division=0,
    )
    errors = rows.loc[predictions != actual].head(3)
    return {
        "accuracy": accuracy_score(actual, predictions),
        "precision": report["macro avg"]["precision"],
        "recall": report["macro avg"]["recall"],
        "f1": report["macro avg"]["f1-score"],
        "ms_per_row": 1000 * elapsed / len(rows),
        "confusion_matrix": confusion_matrix(actual, predictions, labels=[0, 1]).tolist(),
        "report": report,
        "errors": [{"text": row.text, "actual": int(row.label)} for row in errors.itertuples()],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traditional-only", action="store_true")
    args = parser.parse_args(argv)
    raw = read_dataset()
    splits = make_splits(raw)
    keys = [key for key in MODEL_LABELS if key != "distilbert" or not args.traditional_only]
    result = {
        "raw_rows": len(raw), "unique_rows": len(deduplicate(raw)),
        "partitions": {
            name: {"rows": len(rows), "labels": rows["label"].value_counts().sort_index().tolist()}
            for name, rows in splits.items()
        },
        "validation": {},
        "test": {},
    }
    for key in keys:
        model = load_model(key)
        if key != "distilbert":
            result["validation"][key] = evaluate(model, splits["validation"])
        result["test"][key] = evaluate(model, splits["test"])
        print(key, {name: round(result["test"][key][name], 4)
                    for name in ("accuracy", "precision", "recall", "f1", "ms_per_row")}, flush=True)
    output = MODEL_DIR / "evaluation.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(output)


if __name__ == "__main__":
    main()
