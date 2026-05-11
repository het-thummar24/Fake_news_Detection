# SentinelAI News Claim Review

SentinelAI is a Flask-based fake news detection project for reviewing news claims as `REAL`, `FAKE`, or `MISLEADING`. It combines text analysis, optional image signals, trusted-reference similarity, and recent news evidence to produce a confidence score and explanation.

## Features

- User authentication, admin dashboard, prediction history, and analytics.
- REST API for fake news prediction and aggregate metrics.
- Text classification pipeline with training scripts for common fake-news datasets.
- Optional trusted-news reference index for similarity-based verification.
- Optional image analysis for quality/manipulation signals.
- Live recent-news verification through trusted RSS/news results.
- Responsive Flask-rendered UI with dark/light mode.
- Docker support for simple deployment.

## Tech Stack

- Python 3.11
- Flask, Flask-Login, Flask-SQLAlchemy, Flask-Caching
- SQLite by default, configurable through `DATABASE_URL`
- scikit-learn, pandas, numpy, joblib
- PyTorch, torchvision, transformers for optional deep-learning training
- HTML, CSS, and JavaScript templates served by Flask

## Project Structure

```text
.
|-- app.py
|-- backend/
|   |-- config.py
|   |-- models/
|   `-- routes/
|-- datasets/
|-- explainability/
|-- models/
|-- static/
|-- templates/
|-- training/
|-- uploads/
|-- utils/
|-- Dockerfile
|-- docker-compose.yml
`-- requirements.txt
```

## GitHub Notes

This repository is set up so generated and heavy files stay out of Git:

- Local virtual environments and Python caches are ignored.
- `.env` files are ignored, while `.env.example` is kept.
- SQLite runtime databases such as `backend/app.db` are ignored.
- Uploaded files under `uploads/` are ignored except `.gitkeep`.
- Dataset contents under `datasets/` are ignored except docs/placeholders.
- Trained model artifacts under `models/saved/` are ignored except `.gitkeep`.

## Local Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` from the example if you want to customize settings:

```bash
copy .env.example .env
```

Run the app:

```bash
python app.py
```

Open `http://localhost:5000`.

## Demo Login

The app creates a default admin account on first run:

```text
Email: admin@sentinel.ai
Password: Admin@12345
```

Change this before deploying publicly.

## Environment Variables

```text
SECRET_KEY=replace-with-a-long-random-secret
DATABASE_URL=sqlite:///backend/app.db
LIVE_NEWS_ENABLED=1
LIVE_NEWS_DAYS=3
```

## Dataset Placement

Place local dataset files in these folders:

```text
datasets/
|-- fakeddit/
|-- fakenewsnet/
|-- liar/
`-- kaggle_real_fake/
```

Training scripts accept CSV, TSV, JSON, and JSONL files with recognizable `text`, `title`, and `label` columns. LIAR labels such as `pants-fire`, `false`, `half-true`, and `mostly-true` are normalized to `FAKE`, `MISLEADING`, and `REAL`.

## Training

Train the text model:

```bash
python -m training.train_text_model --datasets datasets/liar/train.tsv datasets/kaggle_real_fake/news.csv --output-dir models/saved
```

Build the trusted real-news reference index:

```bash
python -m training.build_reference_index --datasets datasets/kaggle_real_fake/news.csv datasets/fakenewsnet/articles.csv --output-dir models/saved
```

The app automatically loads these artifacts when present:

```text
models/saved/text_pipeline.joblib
models/saved/trusted_reference_index.joblib
```

Optional transformer training:

```bash
python -m training.train_bert_text_model --datasets datasets/liar/train.tsv datasets/kaggle_real_fake/news.csv --base-model distilroberta-base --output-dir models/saved/roberta_news
```

Optional image model training expects this layout:

```text
datasets/images/train/REAL
datasets/images/train/FAKE
datasets/images/train/MISLEADING
datasets/images/val/REAL
datasets/images/val/FAKE
datasets/images/val/MISLEADING
```

Run image training:

```bash
python -m training.train_image_model --data-dir datasets/images --output-dir models/saved
```

## Model Behavior

Large trained model weights and copyrighted datasets are intentionally not committed. Add local dataset copies under `datasets/`, then run the training commands above.

Until trained artifacts exist in `models/saved/`, the app uses a deterministic lightweight fallback based on source cues, suspicious phrasing, trusted-reference availability, live evidence, and image statistics. This keeps the project runnable after cloning.

## REST API

`POST /api/predict`

- Auth required.
- Form fields: `title`, `text`, optional `image`.
- Returns label, confidence, per-class scores, suspicious terms, live evidence matches, and explanation.

`GET /api/analytics`

- Auth required.
- Returns label counts, average confidence, and validation metrics when available.

## Docker

Build and run with Docker Compose:

```bash
docker compose up --build
```

Open `http://localhost:5000`.

## Production Checklist

- Replace `SECRET_KEY`.
- Change or remove the default admin credentials.
- Train and mount real model artifacts.
- Move from SQLite to Postgres or another production database.
- Add HTTPS and a reverse proxy.
- Store uploaded files in object storage.
- Review dataset and model licenses before publishing artifacts.
