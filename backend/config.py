import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-change-me-before-production")
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", f"sqlite:///{BASE_DIR / 'backend' / 'app.db'}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    UPLOAD_FOLDER = BASE_DIR / "uploads"
    MAX_CONTENT_LENGTH = 8 * 1024 * 1024
    CACHE_TYPE = "SimpleCache"
    CACHE_DEFAULT_TIMEOUT = 600
    MODEL_DIR = BASE_DIR / "models" / "saved"
    ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
    LIVE_NEWS_ENABLED = os.environ.get("LIVE_NEWS_ENABLED", "1") == "1"
    LIVE_NEWS_DAYS = int(os.environ.get("LIVE_NEWS_DAYS", "3"))

    DATASET_DIRS = {
        "fakeddit": BASE_DIR / "datasets" / "fakeddit",
        "fakenewsnet": BASE_DIR / "datasets" / "fakenewsnet",
        "liar": BASE_DIR / "datasets" / "liar",
        "kaggle_real_fake": BASE_DIR / "datasets" / "kaggle_real_fake",
    }
