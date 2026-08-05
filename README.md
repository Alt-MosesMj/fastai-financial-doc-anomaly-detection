# Financial Document Anomaly Detection

Fine-tuned deep learning computer vision model (FastAI) that classifies scanned financial documents — receipts and invoices — as **valid** or **anomalous**, as a first-pass automated filter to reduce manual document review load.

```
POST /predict  (scanned document image)
        │
        ▼
{"label": "anomalous", "confidence": 0.94, "probabilities": {...}}
```

## Why this exists

Manual review of scanned financial documents (expense receipts, invoices) doesn't scale — every document gets eyeballed regardless of how likely it is to actually be a problem. This project trains a CNN to triage: documents the model is confident are clean skip manual review; documents that look tampered, corrupted, or structurally abnormal get routed to a human. It's the standard "automate the easy 80%" pattern applied to document ops.

**Docs:** [`docs/approach.md`](docs/approach.md) (why this problem was framed this way, model choice rationale) · [`docs/architecture.md`](docs/architecture.md) (system diagrams) · [`docs/learnings.md`](docs/learnings.md) (real bugs hit getting this running across local/Kaggle/Docker, and why)

## Dataset & methodology

There is no public dataset of real fraudulent financial documents — for the obvious reason that organizations don't publish their fraud cases. So the dataset is built the way document-forensics research actually does it ([DocTamper](https://arxiv.org/abs/2311.03650), [MixTamper](https://arxiv.org/abs/2308.03848)-style pipelines): take real scanned documents, and synthetically manufacture the anomalous class with controlled tampering operations. This keeps the dataset fully reproducible and license-clean, while still exercising the visual artifacts an anomaly-detection model actually needs to learn.

- **Valid class**: real scanned receipts from [SROIE 2019](https://rrc.cvc.uab.es/?ch=13) (`urbikn/sroie-datasetv2` on Kaggle) — 1,000 scanned receipt images from the ICDAR 2019 Robust Reading Competition.
- **Anomalous class**: every valid image gets a synthetically tampered twin (`src/docanomaly/data/tamper.py`), via one of:
  | Operation | Simulates |
  |---|---|
  | `copy_move` | Duplicated line item (forged region pasted elsewhere on the same page) |
  | `splice` | Foreign content spliced in from a different document |
  | `redact_tamper` | Altered/redacted total, date, or amount field |
  | `occlude_field` | Missing or obscured required field |
  | `scan_corruption` | Low-quality anomalous scan (noise, motion blur, skew, heavy JPEG artifacts) |

  Each operation is deterministic given a seed (`tests/test_tamper.py` verifies determinism) and pure CPU image processing — no GPU needed to build the dataset.
- `data/processed/manifest.csv` records every generated sample's split, label, and which tamper operation produced it, for full transparency/reproducibility.

Build it yourself:
```bash
python -m docanomaly.data.build_dataset          # full dataset
python -m docanomaly.data.build_dataset --limit 30 --image-size 128   # quick smoke-sized dataset
```
Needs a free Kaggle account + API token the first time (auto-downloads via `kagglehub`; see `src/docanomaly/data/download.py` for the manual fallback).

## Model & training

- FastAI `vision_learner` on a ResNet backbone (ImageNet-pretrained), `fine_tune()`ed on the valid/anomalous dataset.
- Metrics: accuracy, macro F1, macro precision/recall, ROC-AUC.
- `src/docanomaly/train.py` and `evaluate.py` are hardware-agnostic — the same code runs as a 1-epoch CPU smoke test or a full GPU training run.

**Reproduce the full training run** (free GPU): open [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb) in a new Kaggle Notebook, enable the GPU accelerator + Internet, attach the `urbikn/sroie-datasetv2` dataset, and run all cells. It installs this repo as a package straight from GitHub, builds the dataset, trains a ResNet50 for several epochs, and exports `model.pkl` + evaluation report for you to download back into `models/` and `reports/`.

### Results

ResNet50, 10 epochs, trained on a Kaggle T4 GPU against the full 973-receipt SROIE v2 dataset (294 held-out test images, evaluated via `evaluate.py`):

| Metric | Value |
|---|---|
| Accuracy | 66.7% |
| Macro F1 | 0.653 |
| Macro Precision | 0.697 |
| Macro Recall | 0.667 |
| ROC-AUC | 0.705 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| anomalous | 0.775 | 0.469 | 0.585 | 147 |
| valid | 0.620 | 0.864 | 0.722 | 147 |

The model is noticeably better at recognizing genuinely valid documents than at catching anomalies (46.9% recall on the anomalous class) — it currently over-predicts "valid". That's a reasonable first-pass baseline rather than a finished detector; next iterations worth trying: more epochs/a larger backbone, tuning the synthetic-tamper severity so the artifacts are neither too subtle nor too obvious, and class-weighted loss to push recall up on the anomalous class specifically (missing a real anomaly is costlier than a false alarm in this use case).

`reports/confusion_matrix.png` and `reports/misclassified_examples.png` are generated by `evaluate.py`.

## Serving

`src/api/main.py` — FastAPI service that loads the exported model once and serves predictions.

```bash
pip install -e ".[dev]"
uvicorn api.main:app --reload --app-dir src
```

```bash
curl -X POST http://localhost:8000/predict -F "file=@sample_receipt.jpg"
# {"filename":"sample_receipt.jpg","label":"valid","confidence":0.97,"probabilities":{"valid":0.97,"anomalous":0.03}}

curl http://localhost:8000/health
# {"status":"ok","model_loaded":true}
```

### Docker

```bash
docker build -t docanomaly-api .
docker run -p 8000:8000 docanomaly-api
```

## Project layout

```
src/docanomaly/
  config.py          paths & hyperparameters (hardware-agnostic)
  data/
    tamper.py         synthetic anomaly generation (copy-move, splice, redact, occlude, scan corruption)
    download.py        SROIE v2 fetch via kagglehub
    build_dataset.py   orchestrates split + tampering -> data/processed/
  train.py             FastAI training CLI
  evaluate.py           metrics, confusion matrix, misclassified examples
  inference.py           exported-model wrapper used by the API
src/api/                FastAPI inference service
notebooks/train_kaggle.ipynb   free-GPU training notebook (Kaggle)
tests/                  unit tests (tamper ops are real; inference/API mock the model, no GPU needed in CI)
```

## Development

```bash
make install       # deps + editable package install
make smoke-dataset  # tiny synthetic dataset for local CPU testing
make smoke-train     # 1-epoch CPU training run, exports models/model.pkl
make test              # pytest (fully mocked model — no GPU or trained model required)
make lint                # ruff
make serve                # run the API locally
```

CI (`.github/workflows/ci.yml`) runs lint + tests on every push — no training in CI, since tests mock the model rather than depending on a trained artifact.

## Tech stack

FastAI · PyTorch · FastAPI · Docker · scikit-learn · pytest · GitHub Actions
