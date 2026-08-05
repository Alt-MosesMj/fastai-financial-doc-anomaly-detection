# Approach & Rationale

## The problem, as stated

> Fine-tuned deep learning computer vision models using FastAI to classify scanned financial documents as valid or anomalous, improving automated document review accuracy and reducing manual verification load.

Read literally, this is a binary image classifier that triages scanned financial documents (receipts, invoices) so a human reviewer only has to look at the ones the model is unsure about or flags as suspicious — the "automate the easy 80%" pattern applied to document ops.

## Problem #1: there is no dataset for this

Real fraudulent/tampered financial documents are not public data. Companies that have them don't publish them (liability, customer privacy, competitive sensitivity), and there's no equivalent of ImageNet for "documents someone actually tried to alter." Two options existed:

1. Find some existing forgery-detection dataset (DocTamper, MixTamper, T-SROIE-style academic sets) and hope it fits the "financial document" framing.
2. Build the anomalous class synthetically from real financial documents.

I went with (2), for a reason that matters more than it looks: **this is literally how the document-forensics research field does it.** DocTamper and MixTamper (cited in `README.md`) are themselves built by taking real documents and applying programmatic tampering — copy-move, splicing, inpainting, insertion. Picking option (2) isn't a shortcut taken because real data wasn't available; it's the standard, defensible methodology in the literature, and it has a big practical advantage: full control over label quality and class balance, and zero licensing/privacy risk.

**Dataset chosen:** SROIE v2 (ICDAR 2019 Robust Reading Competition — 973 scanned receipt images, via Kaggle) as the "valid" class. It's real scanned retail receipts — imperfect scans, varied lighting, skew — which is exactly the kind of noisy input a production document pipeline actually sees, as opposed to a clean synthetic mockup.

**Anomalous class construction** (`src/docanomaly/data/tamper.py`): for every valid receipt, generate one tampered twin using one of five operations, chosen because each maps to a real-world failure mode a document review team actually cares about:

| Operation | Real-world equivalent |
|---|---|
| `copy_move` | Duplicated line item — a forged receipt padding a total |
| `splice` | Content pasted in from a different document |
| `redact_tamper` | An altered/blanked total, date, or amount |
| `occlude_field` | A missing or obscured required field |
| `scan_corruption` | A scan bad enough it should be flagged for re-scan, not blind-trusted |

Each op is deterministic given a seed (tested in `tests/test_tamper.py`) and pure CPU image processing — no model, no GPU, so the dataset can be rebuilt identically anywhere (laptop, CI, Kaggle) in seconds.

## Problem #2: what model, and why FastAI

The task asked for FastAI specifically, which settles the framework question. Within that:

- **Transfer learning over training from scratch.** 973 source images (1,946 after tampering) is a small dataset by CV standards. A from-scratch CNN would overfit badly; an ImageNet-pretrained backbone already knows edges, textures, and shapes, and `fine_tune()` only has to adapt that to "does this document look internally consistent."
- **ResNet over more exotic architectures.** This is a well-understood, well-supported, fast-training baseline — the right choice for a first pass at a problem where the real difficulty is the *data* (getting the anomaly signal strong enough to learn), not the architecture. Reaching for a transformer or a bespoke forgery-detection architecture (e.g. two-stream RGB+noise-residual networks used in state-of-the-art forgery detection papers) would be solving a problem this project doesn't have yet — the baseline isn't data-starved because the architecture is too weak, it's accuracy-limited because the tamper signal itself needs tuning (see [`learnings.md`](learnings.md) for the actual numbers).
- **ResNet34 for local smoke tests, ResNet50 for the real Kaggle run.** The local smoke run's only job is to prove `build_dataset.py -> train.py -> evaluate.py -> inference.py -> API` wiring is correct end-to-end on a laptop CPU in a couple of minutes — accuracy is irrelevant there, so the smaller/faster backbone. The Kaggle run's job is to actually learn the task, so the larger backbone with a real epoch budget.
- **Binary classification over anomaly-detection-specific approaches** (autoencoder reconstruction error, one-class SVM on embeddings, etc.). Those approaches earn their complexity when you only have "normal" examples and no labeled anomalies. Here, both classes are constructible and labeled, so a plain supervised classifier is simpler, more sample-efficient, and easier to calibrate a decision threshold for than an unsupervised anomaly score.

## Training strategy

`ImageDataLoaders.from_folder` + `vision_learner(resnet34|resnet50, pretrained)` + `fine_tune()`. Light augmentation only (`max_rotate=8`, mild lighting/zoom, **no** heavy warp) — deliberately restrained, because aggressive augmentation on `copy_move`/`splice`/`occlude_field` samples risks blurring out the very artifact the model is supposed to learn to detect. Metrics tracked: accuracy, macro F1, macro precision/recall, ROC-AUC — macro-averaged because the two classes are (deliberately) balanced 1:1 by construction, so macro and weighted averages coincide here, but macro is the more honest choice if that balance ever changes.

## Production framing

The brief said "production ready," which I read as: a hiring manager should be able to clone this, run `make test`, get a green pytest run with **no GPU and no trained model required** (mocked model in API/inference tests), then separately run the real training on free Kaggle GPU and get a real deployable artifact. That split — cheap, fast, always-green CI vs. expensive, occasional, GPU-bound retraining — is the actual shape of how ML services are operated, and is why the repo is structured the way [`architecture.md`](architecture.md) describes.

## What I'd do differently with more time

Documented honestly rather than glossed over, because a resume project that only shows the happy path is less convincing than one that shows judgment about its own limits:

- **Anomalous-class recall is the weak point** (see the real Kaggle run's numbers in the main README) — the model currently over-predicts "valid." Next iteration: class-weighted loss, more epochs, and probably dialing in the tamper severity (some ops may currently be too subtle to reliably learn from, others may be too obvious and not generalizing to realistic forgeries).
- **A held-out "hard negative" set** — currently the tamper ops that generate train/valid/test anomalies come from the same generator with the same seed scheme; a truly rigorous eval would hold out a tamper *style* the model never trained on, to test generalization rather than memorization of this specific synthetic pipeline's artifacts.
- **Confidence calibration** — the API returns raw softmax probabilities as "confidence," which is a common but known-imperfect proxy; a temperature-scaling calibration pass would make the confidence score more trustworthy for a real "route to human review below threshold X" policy.
