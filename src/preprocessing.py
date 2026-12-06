"""Read public review data and make disjoint, deterministic partitions."""

import re
import unicodedata
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "sentiment.zip"
SEED = 42
SOURCES = {"amazon_cells_labelled.txt": "Amazon", "yelp_labelled.txt": "Yelp"}
TOKEN_PATTERN = r"(?u)\b\w[\w']*\b"


def clean_text(text: str) -> str:
    """Normalize Unicode, case and spaces while preserving negation words."""
    normalized = unicodedata.normalize("NFKC", text).replace("’", "'").casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def read_dataset(path=DATASET):
    if not path.is_file():
        raise FileNotFoundError(f"Download the UCI archive to {path}")
    rows = []
    with ZipFile(path) as archive:
        for filename, source in SOURCES.items():
            member = next(name for name in archive.namelist() if Path(name).name == filename)
            for line in archive.read(member).decode("utf-8-sig").splitlines():
                text, separator, label = line.rpartition("\t")
                if separator and label.strip() in {"0", "1"} and text.strip():
                    rows.append((text.strip(), int(label), source))
    return pd.DataFrame(rows, columns=["text", "label", "source"])


def deduplicate(data):
    """Remove conflicting labels and keep one row per canonical text."""
    keyed = data.assign(key=data["text"].map(clean_text))
    consistent = keyed.groupby("key")["label"].transform("nunique").eq(1)
    return keyed.loc[consistent & keyed["key"].ne("")].drop_duplicates("key").reset_index(drop=True)


def make_splits(data):
    rows = deduplicate(data)
    strata = rows["source"] + rows["label"].astype(str)
    train, reserve = train_test_split(rows, test_size=0.30, random_state=SEED, stratify=strata)
    reserve_strata = reserve["source"] + reserve["label"].astype(str)
    validation, test = train_test_split(
        reserve, test_size=0.50, random_state=SEED, stratify=reserve_strata,
    )
    return {"train": train, "validation": validation, "test": test}
