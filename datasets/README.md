# Dataset Layout

Place real-world datasets here before training:

- `datasets/fakeddit/`
- `datasets/fakenewsnet/`
- `datasets/liar/`
- `datasets/kaggle_real_fake/`

The training scripts accept CSV, TSV, JSON, and JSONL files with recognizable text/title/label columns.
Labels are normalized into `REAL`, `FAKE`, and `MISLEADING`.
