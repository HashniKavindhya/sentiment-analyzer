"""Local Streamlit interface for text, CSV, and held-out comparison."""

import json

import pandas as pd
import streamlit as st

from src.prediction import (
    MAX_CHARS, csv_export, load_model, predict_texts, predict_upload, read_upload,
    validate_text,
)
from src.training import DEFAULT_MODEL, MODEL_DIR, MODEL_LABELS

st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬", layout="wide")


@st.cache_resource
def get_model(key):
    return load_model(key)


st.title("Sentiment Analyzer")
st.caption("Compare locally trained text classifiers with pretrained DistilBERT.")
names = {label: key for key, label in MODEL_LABELS.items()}
selection = st.selectbox("Prediction model", list(names), index=list(MODEL_LABELS).index(DEFAULT_MODEL))
st.caption("Labels are Positive and Negative. Model confidence can be high even when a prediction is wrong.")
single, bulk, comparison = st.tabs(["Single text", "CSV batch", "Evaluation"])

with single:
    text = st.text_area("Review text", max_chars=MAX_CHARS, placeholder="The service was excellent.")
    if st.button("Analyze text", type="primary"):
        try:
            value = validate_text(text)
            result = predict_texts(get_model(names[selection]), [value])[0]
            label, confidence = st.columns(2)
            label.metric("Sentiment", result.label)
            confidence.metric("Model confidence", f"{result.confidence:.1%}")
        except (ValueError, OSError, ImportError, RuntimeError) as error:
            st.error(str(error))

with bulk:
    st.caption("Upload a UTF-8 CSV with a text column and up to 500 data rows.")
    upload = st.file_uploader("Reviews CSV", type="csv")
    if st.button("Analyze CSV", disabled=upload is None):
        try:
            data = read_upload(upload.getvalue())
            result = predict_upload(get_model(names[selection]), data)
            st.dataframe(result, width="stretch", hide_index=True)
            counts = result["sentiment"].value_counts().reindex(["Negative", "Positive"], fill_value=0)
            st.bar_chart(counts.rename("Reviews"))
            st.download_button(
                "Download predictions", csv_export(result).encode("utf-8"),
                file_name="sentiment-predictions.csv", mime="text/csv",
                on_click="ignore",
            )
        except (ValueError, OSError, ImportError, RuntimeError) as error:
            st.error(str(error))

with comparison:
    path = MODEL_DIR / "evaluation.json"
    if path.is_file():
        evidence = json.loads(path.read_text(encoding="utf-8"))
        rows = {
            MODEL_LABELS[key]: {metric: values[metric] for metric in (
                "accuracy", "precision", "recall", "f1", "ms_per_row",
            )}
            for key, values in evidence["test"].items()
        }
        st.write(f"Held-out evaluation on {evidence['partitions']['test']['rows']} reviews.")
        st.dataframe(pd.DataFrame.from_dict(rows, orient="index").round(4), width="stretch")
        st.caption("Precision, recall and F1 are macro averages. CPU timing excludes model loading.")
        model = st.selectbox("Confusion matrix", list(evidence["test"]), format_func=MODEL_LABELS.get)
        st.dataframe(pd.DataFrame(
            evidence["test"][model]["confusion_matrix"],
            index=["Actual negative", "Actual positive"],
            columns=["Predicted negative", "Predicted positive"],
        ), width="stretch")
    else:
        st.info("Run python -m src.evaluation to generate the held-out comparison.")
