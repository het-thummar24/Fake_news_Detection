from flask import Blueprint, abort, render_template
from flask_login import current_user, login_required

from backend.models.prediction import Prediction
from backend.models.user import User
from utils.metrics import aggregate_metrics

admin_bp = Blueprint("admin", __name__)


@admin_bp.route("/")
@login_required
def panel():
    if not current_user.is_admin:
        abort(403)
    predictions = Prediction.query.order_by(Prediction.created_at.desc()).limit(100).all()
    return render_template(
        "admin.html",
        users=User.query.count(),
        predictions=predictions,
        metrics=aggregate_metrics(predictions),
    )
