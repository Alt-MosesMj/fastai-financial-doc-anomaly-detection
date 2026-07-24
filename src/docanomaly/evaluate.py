"""Evaluate an exported FastAI learner on the held-out test split.

Writes reports/metrics.json, reports/confusion_matrix.png and
reports/misclassified_examples.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from fastai.vision.all import get_image_files, load_learner
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from docanomaly.config import DATA_PROCESSED_DIR, MODEL_FILENAME, MODELS_DIR, REPORTS_DIR


def evaluate(
    model_path: Path = MODELS_DIR / MODEL_FILENAME,
    data_dir: Path = DATA_PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    learn = load_learner(model_path)

    test_dir = data_dir / "test"
    test_files = get_image_files(test_dir)
    if not test_files:
        raise RuntimeError(f"No test images found under {test_dir}")

    test_dl = learn.dls.test_dl(test_files, with_labels=True)
    probs, targs, decoded = learn.get_preds(dl=test_dl, with_decoded=True)

    vocab = list(learn.dls.vocab)
    anomalous_idx = vocab.index("anomalous")

    y_true = targs.numpy()
    y_pred = decoded.numpy()
    y_score = probs[:, anomalous_idx].numpy()

    report = classification_report(
        y_true, y_pred, target_names=vocab, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true == anomalous_idx, y_score)
    except ValueError:
        auc = float("nan")

    reports_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "n_test": len(test_files),
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "roc_auc": auc,
        "per_class": {c: report[c] for c in vocab if c in report},
    }
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    _plot_confusion_matrix(cm, vocab, reports_dir / "confusion_matrix.png")
    _plot_misclassified(
        test_files, y_true, y_pred, vocab, reports_dir / "misclassified_examples.png"
    )

    print(json.dumps(metrics, indent=2))
    return metrics


def _plot_confusion_matrix(cm: np.ndarray, vocab: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(vocab)))
    ax.set_yticks(range(len(vocab)))
    ax.set_xticklabels(vocab)
    ax.set_yticklabels(vocab)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_misclassified(
    files, y_true, y_pred, vocab, out_path: Path, max_examples: int = 8
) -> None:
    wrong_idx = [i for i in range(len(files)) if y_true[i] != y_pred[i]][:max_examples]
    if not wrong_idx:
        return
    cols = min(4, len(wrong_idx))
    rows = (len(wrong_idx) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, i in zip(axes, wrong_idx):
        img = Image.open(files[i]).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"true={vocab[y_true[i]]} pred={vocab[y_pred[i]]}", fontsize=9)
        ax.axis("off")
    for ax in axes[len(wrong_idx) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=MODELS_DIR / MODEL_FILENAME)
    parser.add_argument("--data-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    evaluate(model_path=args.model_path, data_dir=args.data_dir, reports_dir=args.reports_dir)


if __name__ == "__main__":
    main()
