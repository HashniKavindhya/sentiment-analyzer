from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation import evaluate
from src.prediction import csv_export, load_model, predict_texts, predict_upload, read_upload
from src.preprocessing import clean_text, deduplicate, make_splits
from src.training import train_pipelines


class ToyModel:
    def predict_proba(self, texts):
        return np.array([[0.1, 0.9] if "good" in text else [0.8, 0.2] for text in texts])


def test_cleaning_keeps_negation_and_normalizes_apostrophe():
    assert clean_text("  This  ISN’T  good. ") == "this isn't good."


def test_dedupe_drops_conflicts_and_normalized_duplicates():
    frame = pd.DataFrame([
        ("Good service", 1, "Yelp"), (" good   service ", 1, "Amazon"),
        ("Poor", 0, "Yelp"), ("poor", 1, "Amazon"),
    ], columns=["text", "label", "source"])
    assert deduplicate(frame)["text"].tolist() == ["Good service"]


def test_partitions_are_disjoint_and_repeatable():
    frame = pd.DataFrame([
        (f"{source} sentiment {label} example {index}", label, source)
        for source in ("Amazon", "Yelp") for label in (0, 1) for index in range(30)
    ], columns=["text", "label", "source"])
    split = make_splits(frame)
    keys = [set(rows["key"]) for rows in split.values()]
    assert [len(key) for key in keys] == [84, 18, 18]
    assert sum(map(len, keys)) == len(set.union(*keys))
    assert make_splits(frame)["test"]["key"].tolist() == split["test"]["key"].tolist()


def test_vocabulary_comes_from_training_only():
    data = pd.DataFrame({"text": ["bad service", "awful", "great food", "good"], "label": [0, 0, 1, 1]})
    model = train_pipelines(data)["tfidf_lr"]
    assert "holdoutonly" not in model.steps[0][1].vocabulary_
    assert model.predict(["great food"])[0] == 1


@pytest.mark.parametrize("contents", [b"title\ngood", b"text\n\"\"\n", b"\xff"])
def test_upload_rejects_bad_schema_blank_or_invalid_encoding(contents):
    with pytest.raises(ValueError):
        read_upload(contents)


def test_upload_predictions_keep_order_and_scores():
    data = read_upload(b"text\ngood meal\nbad service\n")
    result = predict_upload(ToyModel(), data)
    assert result["sentiment"].tolist() == ["Positive", "Negative"]
    assert result["confidence"].tolist() == [0.9, 0.8]


def test_csv_export_escapes_formula_like_review_text():
    result = predict_upload(ToyModel(), pd.DataFrame({"text": ["  =1+1", "good service"]}))
    assert "'  =1+1" in csv_export(result)
    assert result["text"].tolist() == ["  =1+1", "good service"]


def test_predict_rejects_empty_text():
    with pytest.raises(ValueError, match="non-empty"):
        predict_texts(ToyModel(), ["   "])


def test_metric_report_and_matrix_use_label_order():
    data = pd.DataFrame({"text": ["good one", "bad", "good two"], "label": [1, 0, 0]})
    result = evaluate(ToyModel(), data)
    assert result["confusion_matrix"] == [[1, 1], [0, 1]]
    assert result["accuracy"] == pytest.approx(2 / 3)


def test_missing_checkpoint_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="models/distilbert"):
        load_model("distilbert", tmp_path)


def test_streamlit_text_and_evaluation():
    from streamlit.testing.v1 import AppTest
    from src.training import MODEL_DIR

    if not (MODEL_DIR / "evaluation.json").is_file():
        pytest.skip("Run training and evaluation to verify the populated dashboard.")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=25)
    assert not app.exception
    app.button[0].click().run()
    assert "non-empty" in app.error[0].value
    app.text_area[0].input("I loved the excellent service.").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value in {"Positive", "Negative"}
    assert app.dataframe
