"""Evaluate selective prediction and conformal sets under covariate shift."""

import argparse
import json
from pathlib import Path

import numpy as np
from metrics import conformal_cutoff, selective_metrics
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def ece(scores, correct, bins=10):
    """Equal-width top-label expected calibration error."""
    total = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (scores >= lo) & ((scores <= hi) if i == bins - 1 else (scores < hi))
        if mask.any():
            total += mask.mean() * abs(scores[mask].mean() - correct[mask].mean())
    return float(total)


def evaluate(prob, labels, cutoff):
    winners = prob.argmax(axis=1)
    confidence = prob.max(axis=1)
    correct = labels == winners
    sets = (1 - prob) <= cutoff
    set_size = sets.sum(axis=1)
    included = sets[np.arange(len(labels)), labels]
    return {
        "ece": ece(confidence, correct),
        "set_coverage": float(included.mean()),
        "mean_set_size": float(set_size.mean()),
        "singleton": selective_metrics(correct, set_size == 1),
        "per_class": {
            str(label): {
                "set_coverage": float(included[labels == label].mean()),
                "top_label_accuracy": float(correct[labels == label].mean()),
            }
            for label in np.unique(labels)
        },
        "risk_curve": [
            {"threshold": level, **selective_metrics(correct, confidence >= level)}
            for level in (0.34, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
        ],
    }


def experiment(seed=42, alpha=0.1):
    x, y = make_classification(
        n_samples=2400,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        n_classes=3,
        class_sep=0.9,
        random_state=seed,
    )
    x_train, x_rest, y_train, y_rest = train_test_split(
        x, y, test_size=0.4, stratify=y, random_state=seed
    )
    x_cal, x_test, y_cal, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed
    )
    shifted = x_test + np.random.default_rng(seed).normal(0, 1.5, size=x_test.shape)
    report = {}
    for name, model in {
        "raw": RandomForestClassifier(n_estimators=100, random_state=seed),
        "sigmoid": CalibratedClassifierCV(
            RandomForestClassifier(n_estimators=100, random_state=seed),
            method="sigmoid",
            cv=3,
        ),
    }.items():
        model.fit(x_train, y_train)
        prob_cal = model.predict_proba(x_cal)
        cutoff = conformal_cutoff(1 - prob_cal[np.arange(len(y_cal)), y_cal], alpha)
        report[name] = {
            "clean": evaluate(model.predict_proba(x_test), y_test, cutoff),
            "shifted": evaluate(model.predict_proba(shifted), y_test, cutoff),
        }
    return {"seed": seed, "alpha": alpha, "models": report}


def plot(report, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for condition, axis in zip(("clean", "shifted"), axes, strict=True):
        for name, results in report["models"].items():
            valid = [
                item
                for item in results[condition]["risk_curve"]
                if item["selective_risk"] is not None
            ]
            axis.plot(
                [p["coverage"] for p in valid],
                [p["selective_risk"] for p in valid],
                "o-",
                label=name,
            )
        axis.set(xlabel="Accepted fraction", title=condition)
        axis.legend()
    axes[0].set_ylabel("Error among accepted predictions")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = experiment(args.seed, args.alpha)
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot(report, args.output.with_suffix(".png"))
