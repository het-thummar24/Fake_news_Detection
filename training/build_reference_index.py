import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from training.train_text_model import normalize_frame, read_any


def main():
    parser = argparse.ArgumentParser(description="Build trusted real-news reference index.")
    parser.add_argument("--datasets", nargs="+", required=True, help="Trusted real-news dataset files.")
    parser.add_argument("--output-dir", default="models/saved")
    args = parser.parse_args()

    frames = [normalize_frame(read_any(path)) for path in args.datasets]
    data = pd.concat(frames, ignore_index=True)
    real_text = data[data["label"] == "REAL"]["text"].drop_duplicates()
    if real_text.empty:
        raise ValueError("No REAL rows found for reference indexing.")

    vectorizer = TfidfVectorizer(max_features=120000, ngram_range=(1, 2), min_df=2)
    matrix = vectorizer.fit_transform(real_text)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "matrix": matrix,
            "count": int(matrix.shape[0]),
        },
        output_dir / "trusted_reference_index.joblib",
    )
    print(f"Indexed {matrix.shape[0]} trusted reference articles.")


if __name__ == "__main__":
    main()
