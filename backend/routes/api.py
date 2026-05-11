import json
from copy import deepcopy
from datetime import date

from flask import Blueprint, current_app, jsonify, request
from flask_login import current_user, login_required

from backend.extensions import cache, db
from backend.models.prediction import Prediction
from utils.file_utils import compress_image, save_validated_image
from utils.hashing import stable_hash
from utils.metrics import aggregate_metrics
from utils.multimodal_detector import MultiModalFakeNewsDetector

api_bp = Blueprint("api", __name__)


def get_detector():
    detector = current_app.extensions.get("detector")
    if detector is None:
        detector = MultiModalFakeNewsDetector(
            model_dir=current_app.config["MODEL_DIR"],
            dataset_dirs=current_app.config["DATASET_DIRS"],
            live_news_enabled=current_app.config["LIVE_NEWS_ENABLED"],
            live_news_days=current_app.config["LIVE_NEWS_DAYS"],
        )
        current_app.extensions["detector"] = detector
    return detector


@api_bp.route("/predict", methods=["POST"])
@login_required
def predict():
    title = request.form.get("title", "").strip()
    text = request.form.get("text", "").strip()
    if len(f"{title} {text}".strip()) < 20:
        return jsonify({"error": "Please provide a news claim or article of at least 20 characters."}), 400

    image_path = None
    upload = request.files.get("image")
    if upload and upload.filename:
        try:
            image_path = save_validated_image(upload, current_app.config)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        compress_image(image_path)

    cache_key = stable_hash(
        f"{date.today().isoformat()}|{current_app.config['LIVE_NEWS_DAYS']}|{title}|{text}|{image_path or ''}"
    )
    cached = cache.get(cache_key)
    result = deepcopy(cached) if cached else get_detector().predict(text=text, title=title, image_path=image_path)
    if not cached:
        cache.set(cache_key, deepcopy(result))

    prediction = Prediction(
        user_id=current_user.id,
        title=title,
        text=text,
        image_path=str(image_path) if image_path else None,
        label=result["label"],
        confidence=result["confidence"],
        text_score=result["text_score"],
        image_score=result.get("image_score"),
        clickbait_score=result["clickbait_score"],
        manipulated_score=result["manipulated_score"],
        explanation=result["explanation"],
        suspicious_terms=json.dumps(result["suspicious_terms"]),
    )
    db.session.add(prediction)
    db.session.commit()

    response = deepcopy(result)
    response["id"] = prediction.id
    return jsonify(response)


@api_bp.route("/analytics")
@login_required
def analytics():
    predictions = Prediction.query.order_by(Prediction.created_at.asc()).all()
    return jsonify(aggregate_metrics(predictions))
