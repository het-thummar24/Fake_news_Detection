from flask import Blueprint, render_template
from flask_login import login_required

from backend.models.prediction import Prediction

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    return render_template("index.html")


@main_bp.route("/dashboard")
@login_required
def dashboard():
    recent = Prediction.query.order_by(Prediction.created_at.desc()).limit(8).all()
    total = Prediction.query.count()
    fake = Prediction.query.filter(Prediction.label.in_(["FAKE", "MISLEADING"])).count()
    real = Prediction.query.filter_by(label="REAL").count()
    average_confidence = round(
        sum(item.confidence for item in recent) / len(recent),
        1,
    ) if recent else 0
    return render_template(
        "dashboard.html",
        recent=recent,
        total=total,
        fake=fake,
        real=real,
        average_confidence=average_confidence,
    )


@main_bp.route("/history")
@login_required
def history():
    predictions = Prediction.query.order_by(Prediction.created_at.desc()).all()
    return render_template("history.html", predictions=predictions)
