# Sentiment Analyzer

Compare three traditional text classifiers with pretrained DistilBERT on the same held-out Amazon and Yelp review sentences. The local Streamlit dashboard supports single reviews, CSV batches, downloadable results, distribution charts, and a measured model comparison. The classification labels are **Positive** and **Negative**.

## Architecture

```text
UCI archive -> clean and deduplicate -> seeded 70/15/15 split
   training partition -> sklearn vectorizers and classifiers -> joblib
   fixed test partition -> fitted pipelines and pretrained DistilBERT -> evaluation.json
   single text / CSV -> selected model -> label, confidence and downloadable results
```

| Path | Responsibility |
| --- | --- |
| `src/preprocessing.py` | Load the archive, normalize text and make disjoint, stratified splits |
| `src/training.py` | Fit Bag of Words and TF-IDF pipelines on training data |
| `src/prediction.py` | Load local artifacts, enforce binary labels and validate CSV input |
| `src/evaluation.py` | Measure accuracy, macro precision/recall/F1, per-class reports, confusion matrices and CPU timing |
| `app.py` | Streamlit workflow and charts |
| `notebooks/` | Six executed lessons covering data, preprocessing, features, training, transformers and evaluation |
| `tests/` | Pytest pipeline/dashboard checks and earlier VADER CLI tests |

Python, pandas, NumPy, scikit-learn and joblib cover the tabular and traditional-learning workflow. Hugging Face Transformers and PyTorch run DistilBERT on CPU. Matplotlib renders notebook figures. Streamlit supplies the UI. The earlier VADER CLI remains separately available as `sentiment.py`; it is outside the trained binary comparison.

## Dataset and model

UCI's *Sentiment Labelled Sentences* contains 3,000 balanced binary sentences from Amazon, Yelp and IMDb. This project uses the 2,000 Amazon/Yelp sentences. It excludes IMDb to reduce the movie-review domain overlap with SST-2. Normalized text matches are collapsed and conflicting labels are removed before seeded stratification by source and label. The curated sentences are short, balanced, and omit neutral examples. The split prevents exact normalized duplicates from crossing partitions. Near-duplicates and overlap with pretrained corpora remain possible. SST-2 and the selected UCI sources have different stated origins. The complete pretraining corpus is unavailable for row-level overlap verification. [UCI dataset and CC BY 4.0 license](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) · [DistilBERT model card](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)

The pretrained checkpoint is `distilbert/distilbert-base-uncased-finetuned-sst-2-english`, pinned to revision `714eb0fa89d2f80546fda750413ed43d93601a13`. Its single safetensors weights file is 267,832,558 bytes (about 267.8 MB). It runs inference only, with a 256-token limit. The sklearn experiments fit Bag of Words/Naive Bayes, TF-IDF/Naive Bayes and unigram/bigram TF-IDF/logistic regression on training rows only.

Dataset credit goes to Dimitrios Kotzias (2015), whose dataset accompanied the KDD paper *From Group to Individual Labels Using Deep Features*. This adaptation selects two sources and normalizes text for deduplication with seed `42` for both split steps. [Dataset DOI](https://doi.org/10.24432/C57604)

## Run locally

Open PowerShell and change into this folder. Use Python 3.12 and the shared environment if its packages are already available.

```powershell
Set-Location 'D:\DeveloperPortfolio\02-ai-machine-learning\sentiment-analyzer'
$python = '..\semantic-search-learning\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-ml.txt
```

Skip installation if the needed packages are installed. If you need an isolated environment, use `py -3.12 -m venv .venv` and set `$python = '.\.venv\Scripts\python.exe'` before installing. The full DistilBERT path uses CPU PyTorch. Prepare the licensed archive and checkpoints only if they are absent.

```powershell
New-Item -ItemType Directory -Force data,models\distilbert | Out-Null
if (-not (Test-Path -LiteralPath 'data\sentiment.zip')) {
    curl.exe -fL 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip' -o 'data\sentiment.zip'
    if ($LASTEXITCODE -ne 0) { throw 'Dataset download failed.' }
}
$base = 'https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/resolve/714eb0fa89d2f80546fda750413ed43d93601a13'
foreach ($file in @('config.json','tokenizer_config.json','vocab.txt','model.safetensors')) {
    $target = Join-Path 'models\distilbert' $file
    if (-not (Test-Path -LiteralPath $target)) {
        curl.exe -fL "$base/$file" -o "$target.download"
        if ($LASTEXITCODE -ne 0) { throw "Checkpoint download failed: $file" }
        Move-Item -LiteralPath "$target.download" -Destination $target
    }
}
& $python -m src.training
& $python -m src.evaluation
& $python -m streamlit run .\app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

If you are comparing traditional models only, skip the checkpoint download and run `& $python -m src.evaluation --traditional-only`. Choose an installed traditional model in the dashboard. App inference uses local files. Load only model artifacts that you built or trust.

## Application Screenshots

### Positive prediction

![Single-text dashboard with a Positive prediction and 75.6% model confidence](docs/images/single-text-positive.png)

*TF-IDF logistic regression labels “I absolutely love this product!” as Positive with 75.6% model confidence.*

### Negative prediction

![Single-text dashboard with a Negative prediction and 71.3% model confidence](docs/images/single-text-negative.png)

*The same model labels “This was a terrible experience.” as Negative with 71.3% model confidence.*

### Model evaluation

![Evaluation dashboard with metrics for four models and a confusion matrix for Bag of Words Naive Bayes](docs/images/evaluation-dashboard.png)

*The Evaluation tab compares four models on 298 held-out reviews. The confusion matrix shows results for the selected Bag of Words Naive Bayes model.*

## Measured results

2,000 selected source rows became 1,983 unique, consistently labelled sentences.

| Split | Rows | Negative | Positive |
| --- | ---: | ---: | ---: |
| Train | 1,388 | 695 | 693 |
| Validation | 297 | 148 | 149 |
| Test | 298 | 150 | 148 |

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | CPU ms/row |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bag of Words / Naive Bayes | 0.7953 | 0.7954 | 0.7952 | 0.7952 | 0.048 |
| TF-IDF / Naive Bayes | 0.8087 | 0.8091 | 0.8086 | 0.8086 | 0.098 |
| TF-IDF / Logistic Regression | 0.7886 | 0.7887 | 0.7885 | 0.7885 | 0.107 |
| DistilBERT / SST-2 (pretrained) | 0.9128 | 0.9130 | 0.9128 | 0.9127 | 259.741 |

DistilBERT / SST-2 (pretrained) had the highest macro F1 on this holdout. TF-IDF / Naive Bayes led the traditional models on validation.

Validation scores are used for traditional model comparison. The test set is shared across every row in the table. Precision, recall and F1 are macro means across both labels. The warmed batch timing excludes startup and model loading. Inspect [the evaluation notebook](notebooks/06_model_evaluation.ipynb) for classification reports, confusion matrices, and negation, sarcasm, ambiguity and mixed-sentiment examples.

## Learn, test and capture screenshots

Open `& $python -m jupyterlab .\notebooks` after running training and evaluation. Work through [dataset exploration](notebooks/01_dataset_exploration.ipynb), [preprocessing](notebooks/02_text_preprocessing.ipynb), [features](notebooks/03_feature_extraction.ipynb), [traditional training](notebooks/04_traditional_model_training.ipynb), [DistilBERT](notebooks/05_transformer_sentiment_analysis.ipynb) and [evaluation](notebooks/06_model_evaluation.ipynb). Use the same Python kernel.

Use [the testing guide](docs/TESTING.md) for exact demo inputs, test output and screenshot filenames. Confidence is a model score and can be high for an incorrect prediction. Short English reviews suit this benchmark. Long reviews can be truncated by DistilBERT, and the binary models have difficulty with sarcasm and genuinely mixed text. Future work could evaluate calibration and domain transfer on a larger, independently collected corpus.

## Executed notebook figure

![Confusion matrices from the shared sentiment holdout](docs/images/sentiment-matrices.png)
