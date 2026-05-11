from datetime import datetime

from backend.extensions import db


class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    title = db.Column(db.String(255), nullable=True)
    text = db.Column(db.Text, nullable=False)
    image_path = db.Column(db.String(500), nullable=True)
    label = db.Column(db.String(30), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    text_score = db.Column(db.Float, nullable=False)
    image_score = db.Column(db.Float, nullable=True)
    clickbait_score = db.Column(db.Float, nullable=False, default=0.0)
    manipulated_score = db.Column(db.Float, nullable=False, default=0.0)
    explanation = db.Column(db.Text, nullable=False)
    suspicious_terms = db.Column(db.Text, nullable=False, default="[]")
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
