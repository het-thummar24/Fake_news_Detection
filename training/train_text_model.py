import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


LABEL_NORMALIZATION = {
    "true": "REAL",
    "mostly-true": "REAL",
    "half-true": "MISLEADING",
    "barely-true": "MISLEADING",
    "false": "FAKE",
    "pants-fire": "FAKE",
    "real": "REAL",
    "fake": "FAKE",
    "misleading": "MISLEADING",
}


def read_any(path):
    path = Path(path)
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if path.suffix.lower() == ".json":
        return pd.read_json(path)
    if path.suffix.lower() in {".tsv"}:
        return pd.read_csv(path, sep="\t", header=None)
    return pd.read_csv(path)


def normalize_frame(frame):
    candidates = {
        "text": ["text", "statement", "article", "content", "body", "news"],
        "title": ["title", "headline"],
        "label": ["label", "class", "target", "truthfulness", "type"],
    }
    columns = {str(col).lower(): col for col in frame.columns}

    def pick(names):
        for name in names:
            if name in columns:
                return columns[name]
        return None

    text_col = pick(candidates["text"])
    title_col = pick(candidates["title"])
    label_col = pick(candidates["label"])

    if text_col is None and frame.shape[1] >= 3:
        label_col = label_col or frame.columns[1]
        text_col = frame.columns[2]
    if text_col is None or label_col is None:
        raise ValueError("Dataset must include recognizable text and label columns.")

    text = frame[text_col].fillna("").astype(str)
    if title_col:
        text = frame[title_col].fillna("").astype(str) + "\n" + text
    labels = (
        frame[label_col]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda value: LABEL_NORMALIZATION.get(value, value.upper()))
    )
    normalized = pd.DataFrame({"text": text, "label": labels})
    return normalized[normalized["label"].isin(["REAL", "FAKE", "MISLEADING"])]


def load_datasets(paths):
    frames = [normalize_frame(read_any(path)) for path in paths]
    data = pd.concat(frames, ignore_index=True).dropna()
    data = data[data["text"].str.len() > 40]
    return data.drop_duplicates(subset=["text"])


def main():
    parser = argparse.ArgumentParser(description="Train the text fake-news detector.")
    parser.add_argument("--datasets", nargs="+", required=True, help="CSV/TSV/JSONL dataset paths.")
    parser.add_argument("--output-dir", default="models/saved")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_datasets(args.datasets)
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"],
        data["label"],
        test_size=0.18,
        random_state=42,
        stratify=data["label"],
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=90000,
                    ngram_range=(1, 2),
                    min_df=2,
                    strip_accents="unicode",
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1200,
                    class_weight="balanced",
                    multi_class="auto",
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    report = classification_report(y_test, pipeline.predict(x_test), output_dict=True)

    joblib.dump(pipeline, output_dir / "text_pipeline.joblib")
    (output_dir / "label_map.json").write_text(
        json.dumps({label: label for label in pipeline.classes_}, indent=2),
        encoding="utf-8",
    )
    (output_dir / "text_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved text model and metrics to {output_dir}")


if __name__ == "__main__":
    main()
