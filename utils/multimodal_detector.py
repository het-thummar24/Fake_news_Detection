import json
import math
import re
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageStat

from utils.live_news_verifier import LiveNewsVerifier


SUSPICIOUS_PATTERNS = [
    "shocking",
    "you won't believe",
    "secret",
    "exposed",
    "miracle",
    "viral",
    "breaking!!!",
    "censored",
    "must see",
    "doctors hate",
]


class MultiModalFakeNewsDetector:
    def __init__(self, model_dir, dataset_dirs, live_news_enabled=True, live_news_days=3):
        self.model_dir = Path(model_dir)
        self.dataset_dirs = dataset_dirs
        self.text_model_path = self.model_dir / "text_pipeline.joblib"
        self.label_path = self.model_dir / "label_map.json"
        self.reference_path = self.model_dir / "trusted_reference_index.joblib"
        self.text_model = self._load(self.text_model_path)
        self.reference_index = self._load(self.reference_path)
        self.label_map = self._load_label_map()
        self.live_news = LiveNewsVerifier(enabled=live_news_enabled, days=live_news_days)

    def _load(self, path):
        return joblib.load(path) if path.exists() else None

    def _load_label_map(self):
        if self.label_path.exists():
            return json.loads(self.label_path.read_text(encoding="utf-8"))
        return {"0": "FAKE", "1": "REAL", "2": "MISLEADING"}

    def predict(self, text, title="", image_path=None):
        body = f"{title}\n{text}".strip()
        text_probs = self._text_probabilities(body)
        reference_boost = self._reference_similarity(body)
        clickbait_score = self._clickbait_score(body)
        image_score = self._image_score(image_path) if image_path else None
        manipulated_score = image_score["manipulated"] if image_score else 0.0
        live_evidence = self.live_news.verify(text=body, title=title)
        live_score = live_evidence["score"] / 100

        real_score = text_probs["REAL"] + reference_boost * 0.25
        fake_score = text_probs["FAKE"] + clickbait_score * 0.16 + manipulated_score * 0.18
        misleading_score = text_probs["MISLEADING"] + max(clickbait_score, manipulated_score) * 0.12

        if live_evidence["status"] == "VERIFIED":
            real_score += live_score * 2.4
            fake_score -= live_score * 0.3
            misleading_score -= live_score * 0.15
            if clickbait_score > 0.48 or manipulated_score > 0.58:
                misleading_score += 0.55
        elif live_evidence["status"] == "PARTIAL_MATCH":
            real_score += live_score * 0.65
            misleading_score += live_score * 0.25

        if image_score:
            fake_score += image_score["fake_signal"] * 0.12
            real_score += image_score["real_signal"] * 0.08

        scores = self._softmax({"REAL": real_score, "FAKE": fake_score, "MISLEADING": misleading_score})
        label = max(scores, key=scores.get)
        confidence = round(scores[label] * 100, 2)
        if live_evidence["status"] == "VERIFIED" and label == "REAL":
            confidence = max(confidence, round(min(96.0, 84 + live_score * 12), 2))

        suspicious_terms = self._suspicious_terms(body)
        explanation = self._explain(
            label,
            confidence,
            reference_boost,
            clickbait_score,
            manipulated_score,
            live_evidence,
        )

        return {
            "label": label,
            "confidence": confidence,
            "scores": {key: round(value * 100, 2) for key, value in scores.items()},
            "text_score": round(max(text_probs.values()) * 100, 2),
            "image_score": round(image_score["quality"] * 100, 2) if image_score else None,
            "clickbait_score": round(clickbait_score * 100, 2),
            "manipulated_score": round(manipulated_score * 100, 2),
            "suspicious_terms": suspicious_terms,
            "explanation": explanation,
            "live_evidence": live_evidence,
            "heatmap_url": None,
        }

    def _text_probabilities(self, text):
        if self.text_model and hasattr(self.text_model, "predict_proba"):
            probs = self.text_model.predict_proba([text])[0]
            classes = [self.label_map.get(str(cls), str(cls)) for cls in self.text_model.classes_]
            return self._normalize(dict(zip(classes, probs)))

        lowered = text.lower()
        suspicious = len(self._suspicious_terms(text))
        source_markers = len(re.findall(r"\b(reuters|ap news|associated press|bbc|who|un|court|according to)\b", lowered))
        numbers = len(re.findall(r"\b\d{2,}\b", lowered))
        fake = 0.28 + min(suspicious * 0.08, 0.36)
        real = 0.34 + min(source_markers * 0.08 + numbers * 0.01, 0.32)
        misleading = 0.25 + min(abs(fake - real) * 0.25 + suspicious * 0.025, 0.24)
        return self._normalize({"REAL": real, "FAKE": fake, "MISLEADING": misleading})

    def _reference_similarity(self, text):
        if not self.reference_index:
            return 0.0
        vectorizer = self.reference_index.get("vectorizer")
        matrix = self.reference_index.get("matrix")
        if vectorizer is None or matrix is None:
            return 0.0
        query = vectorizer.transform([text])
        similarities = (query @ matrix.T).toarray()[0]
        return float(np.max(similarities)) if similarities.size else 0.0

    def _image_score(self, image_path):
        try:
            image = Image.open(image_path).convert("RGB").resize((224, 224))
            stat = ImageStat.Stat(image)
            variance = float(np.mean(stat.var))
            entropy = float(image.entropy())
            manipulated = min(max((variance / 9000.0) + (1.0 if entropy < 3.2 else 0.0) * 0.2, 0), 1)
            real_signal = min(entropy / 8.0, 1)
            fake_signal = min(manipulated * 0.7 + (0.2 if entropy < 4 else 0), 1)
            return {
                "quality": min(entropy / 8.0 + variance / 20000.0, 1),
                "manipulated": manipulated,
                "real_signal": real_signal,
                "fake_signal": fake_signal,
            }
        except Exception:
            return {"quality": 0.0, "manipulated": 0.25, "real_signal": 0.0, "fake_signal": 0.25}

    def _clickbait_score(self, text):
        lowered = text.lower()
        hits = sum(1 for pattern in SUSPICIOUS_PATTERNS if pattern in lowered)
        punctuation = min(text.count("!") / 5, 1)
        caps_tokens = len(re.findall(r"\b[A-Z]{4,}\b", text))
        return min(hits * 0.12 + punctuation * 0.15 + caps_tokens * 0.04, 1.0)

    def _suspicious_terms(self, text):
        lowered = text.lower()
        found = [pattern for pattern in SUSPICIOUS_PATTERNS if pattern in lowered]
        return found[:10]

    def _explain(self, label, confidence, reference_boost, clickbait_score, manipulated_score, live_evidence):
        reasons = []
        if live_evidence["status"] == "VERIFIED":
            best_match = live_evidence["matches"][0] if live_evidence["matches"] else None
            if best_match:
                reasons.append(f"recent trusted reporting from {best_match['source']} matched the claim")
            else:
                reasons.append("recent trusted reporting matched the claim")
        elif live_evidence["status"] == "PARTIAL_MATCH":
            reasons.append("recent reports are related but do not fully verify every detail")
        if reference_boost > 0.18:
            reasons.append("high similarity to indexed trusted-news references")
        if clickbait_score > 0.25:
            reasons.append("clickbait language and exaggerated framing")
        if manipulated_score > 0.35:
            reasons.append("image-quality signals commonly associated with manipulation")
        if not reasons:
            reasons.append("textual style, source cues, and multimodal fusion score")
        return f"{label} at {confidence}% confidence based on " + ", ".join(reasons) + "."

    def _softmax(self, scores):
        exp = {key: math.exp(value) for key, value in scores.items()}
        total = sum(exp.values())
        return {key: value / total for key, value in exp.items()}

    def _normalize(self, scores):
        for label in ("REAL", "FAKE", "MISLEADING"):
            scores.setdefault(label, 0.01)
        total = sum(float(value) for value in scores.values())
        return {key: float(value) / total for key, value in scores.items()}
