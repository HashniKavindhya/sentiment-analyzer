# Manual and automated testing

## Prepare the environment

1. Open **PowerShell**. Navigate to the project and choose the shared Python if it works on your machine.

```powershell
Set-Location 'D:\DeveloperPortfolio\02-ai-machine-learning\sentiment-analyzer'
$python = '..\semantic-search-learning\.venv\Scripts\python.exe'
& $python --version
```

2. Follow [Setup in the README](../README.md#run-locally) to install the needed packages, download the official files and generate the models. If activation is available, run `& '..\semantic-search-learning\.venv\Scripts\Activate.ps1'`. Activation is optional when using the explicit interpreter path. Use an isolated environment only when the shared environment lacks compatible packages.
3. From the project directory, start the local app and open `http://127.0.0.1:8501`.

```powershell
& $python -m streamlit run .\app.py --server.address 127.0.0.1
```

## Test the dashboard

| Page or control | Steps | Successful result |
| --- | --- | --- |
| **Single text** | Select **TF-IDF / Logistic Regression**, paste `I loved the excellent service.`, and click **Analyze text**. | A binary sentiment and percentage score appear. |
| **Single text** | Clear the field and click **Analyze text**. | An inline error asks for non-empty text. |
| **Model selector** | Select **DistilBERT / SST-2 (pretrained)** and analyze `The meal was not wonderful.`. | A binary result is shown using local CPU inference. The measured notebook example shows Negative. |
| **CSV batch** | Upload `examples\reviews.csv` and click **Analyze CSV**. | Three rows appear with sentiment and confidence columns. Both bars summarize the output. |
| **CSV batch** | Click **Download predictions**. Open `sentiment-predictions.csv`. | Header is `text,sentiment,confidence`. Three data rows appear in original order. Formula-style prefixes in review text are escaped for spreadsheets. |
| **CSV batch** | Upload a CSV with header `title` instead of `text`. | Inline error says the CSV needs a `text` column. |
| **Evaluation** | Select a checkpoint in **Confusion matrix**. | Four model rows appear with accuracy, macro precision, recall, F1 and timings. The matrix totals match the holdout size. |

## Automated checks

```powershell
& $python -m pip install vaderSentiment==3.3.2
& $python -m pytest -q
```

The verified run completed 20 tests and 11 passing subtests. The pipeline suite verifies deterministic disjoint splits, treatment of negation, training-only vocabulary, CSV validation and escaping, prediction order, metrics and basic dashboard navigation. The earlier VADER tests cover the preserved CLI. Generate artifacts before running tests so the Streamlit test can load the populated evaluation page. The browser upload, download and screenshots in the table are manual checks.

If Windows blocks pytest from reading its temporary directory, use a fresh folder inside the ignored models directory.

```powershell
$pytestTemp = Join-Path (Resolve-Path .\models) ('pytest-' + [guid]::NewGuid().ToString('N'))
& $python -m pytest -q --basetemp $pytestTemp
```

## Notebook checks

```powershell
& $python -m jupyterlab .\notebooks
```

Open the lessons in numbered order and use **Run > Run All Cells** with the project Python kernel. Lesson 01 should show the source totals and plots. Lesson 04 prints validation metrics for three local models. Lesson 05 prints tokenized input and CPU predictions from the pinned checkpoint. Lesson 06 displays classification reports, matrices and four diagnostic examples. Compare the numeric output with [the measured README table](../README.md#measured-results).

## Troubleshooting

- A missing archive means `data\sentiment.zip` is absent. Keep the official ZIP intact.
- Missing joblib files require `& $python -m src.training`. After a model change, rerun `& $python -m src.evaluation`.
- A missing Transformer artifact requires all four files in `models\distilbert\`. The base URL and revision are in the README.
- If the port is busy, add `--server.port 8502` and open `http://127.0.0.1:8502`.
- CSV files must be UTF-8, have a `text` header, and contain 1 to 500 nonblank reviews.

## Portfolio captures

Create `D:\DeveloperPortfolio\portfolio-screenshots\sentiment\` outside the repository. Use the sample text and CSV above. Save the **Single text** result as `sentiment-single.png`, the **CSV batch** table and bars as `sentiment-csv.png`, and the **Evaluation** page as `sentiment-evaluation.png`. Use Win+Shift+S and crop personal paths.
