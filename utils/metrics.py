from collections import Counter
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


def _percent(value):
    return round(float(value) * 100, 2)


def _model_quality():
    metrics_path = BASE_DIR / "models" / "saved" / "text_metrics.json"
    if not metrics_path.exists():
        return {
            "quality": {
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1": None,
            },
            "quality_source": "No validation metrics found. Train the text model to populate this panel.",
        }

    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    macro = report.get("macro avg", {})
    return {
        "quality": {
            "accuracy": _percent(report.get("accuracy", 0)),
            "precision": _percent(macro.get("precision", 0)),
            "recall": _percent(macro.get("recall", 0)),
            "f1": _percent(macro.get("f1-score", 0)),
        },
        "quality_source": "Loaded from models/saved/text_metrics.json",
    }


def aggregate_metrics(predictions):
    labels = [item.label for item in predictions]
    counts = Counter(labels)
    total = max(len(labels), 1)
    confidence = round(
        sum(item.confidence for item in predictions) / total if predictions else 0,
        2,
    )
    quality = _model_quality()
    return {
        "total": len(labels),
        "labels": {
            "REAL": counts.get("REAL", 0),
            "FAKE": counts.get("FAKE", 0),
            "MISLEADING": counts.get("MISLEADING", 0),
        },
        "average_confidence": confidence,
        "quality": quality["quality"],
        "quality_source": quality["quality_source"],
        "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    }
