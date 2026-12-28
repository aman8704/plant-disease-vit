"""Measure the saved model on the untouched test set.

Run:  python -m src.evaluate
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import PlantVillageDataset
from src.labels import HEALTHY, NOT_ASSESSED, parse_class_name
from src.model import BEST_MODEL_DIR, ROOT, load_trained_model
from src.preprocessing import eval_transform

REPORTS = ROOT / "reports"


def compute_metrics(y_true, y_pred) -> dict:
    """macro = every class counts equally; weighted = big classes count more."""
    labels = sorted(set(y_true))  # average over classes that really occur in the test data
    result = {"accuracy": accuracy_score(y_true, y_pred)}
    for average in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=average, zero_division=0)
        result.update({f"precision_{average}": p, f"recall_{average}": r, f"f1_{average}": f})
    return {k: float(v) for k, v in result.items()}


def plot_confusion(y_true, y_pred, labels, title, path):
    """Each row shows where the true class went, as a fraction of that row."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    matrix /= np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    size = max(7, len(labels) * 0.42)
    plt.figure(figsize=(size + 2, size))
    sns.heatmap(matrix, xticklabels=labels, yticklabels=labels, cmap="Greens", vmin=0, vmax=1,
                annot=len(labels) <= 25, fmt=".2f", annot_kws={"size": 7})
    plt.title(title), plt.xlabel("Predicted"), plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_history(history_file: Path):
    epochs = json.loads(history_file.read_text())["epochs"]
    x = [e["epoch"] for e in epochs]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, key in zip(axes, ("loss", "accuracy")):
        for split in ("train", "val"):
            axis.plot(x, [e[f"{split}_{key}"] for e in epochs], marker="o", label=split)
        axis.set(title=key.title(), xlabel="Epoch", xticks=x)
        axis.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "training_curves.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=BEST_MODEL_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, help="evaluate a random subset only (trial runs)")
    args = parser.parse_args()

    model, device = load_trained_model(args.model_dir)
    test_set = PlantVillageDataset("test", eval_transform(), limit=args.limit)
    classes = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if classes != test_set.classes:
        raise SystemExit("The model's classes do not match the dataset split.")

    truth, predicted = [], []
    with torch.inference_mode():
        for images, labels in tqdm(DataLoader(test_set, batch_size=args.batch_size, num_workers=4), disable=None):
            predicted += model(pixel_values=images.to(device)).logits.argmax(1).cpu().tolist()
            truth += labels.tolist()

    # Derive the plant and disease tasks from the combined class.
    parsed = [parse_class_name(c) for c in classes]
    # Disease and health are only scored where the true health is known.
    known = [(t, p) for t, p in zip(truth, predicted) if parsed[t][1] != NOT_ASSESSED]
    species = [(t, p) for t, p in zip(truth, predicted) if parsed[t][1] == NOT_ASSESSED]

    views = {
        "combined": ([classes[i] for i in truth], [classes[i] for i in predicted]),
        "plant": ([parsed[i][0] for i in truth], [parsed[i][0] for i in predicted]),
        "disease": ([parsed[t][1] for t, _ in known], [parsed[p][1] for _, p in known]),
        "health": (["Healthy" if parsed[t][1] == HEALTHY else "Diseased" for t, _ in known],
                   ["Healthy" if parsed[p][1] == HEALTHY else "Diseased" for _, p in known]),
    }

    REPORTS.mkdir(exist_ok=True)
    metrics = {"test_images": len(truth), "plantvillage_images": len(known), "indian_images": len(species)}
    for name, pairs in (("plantvillage_accuracy", known), ("indian_accuracy", species)):
        if pairs:
            metrics[name] = float(np.mean([t == p for t, p in pairs]))
    for name, (y_true, y_pred) in views.items():
        labels = sorted(set(y_true) | set(y_pred))
        metrics[name] = compute_metrics(y_true, y_pred)
        report = classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0)
        (REPORTS / f"classification_report_{name}.txt").write_text(report)
        plot_confusion(y_true, y_pred, labels, f"Confusion matrix: {name}", REPORTS / f"confusion_matrix_{name}.png")

    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    history = args.model_dir / "history.json"
    if history.exists():
        plot_history(history)
        (REPORTS / "history.json").write_text(history.read_text())

    print(f"\nTest images: {len(truth)}")
    print(f"{'task':10s}{'accuracy':>10s}{'precision':>11s}{'recall':>9s}{'f1':>9s}   (macro averages)")
    for name in views:
        m = metrics[name]
        print(f"{name:10s}{m['accuracy']:10.4f}{m['precision_macro']:11.4f}{m['recall_macro']:9.4f}{m['f1_macro']:9.4f}")
    for key in ("plantvillage_accuracy", "indian_accuracy"):
        if key in metrics:
            print(f"{key}: {metrics[key]:.4f}")
    print(f"Reports saved in {REPORTS}")


if __name__ == "__main__":
    main()
