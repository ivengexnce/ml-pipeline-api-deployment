import os
import sys
import json
import time
import pickle
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

# Include pipeline module in sys.path
sys.path.append(os.path.join(os.path.dirname(__file__), "pipeline"))
from preprocess import clean_text

app = Flask(__name__)
_allowed_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
CORS(app, origins=_allowed_origins)


@app.after_request
def add_security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return resp

# Rate limiter: max 100 requests per minute per IP
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["100 per minute"],
    storage_uri="memory://"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

# Lazy-load model and vectorizer at application startup
vectorizer = None
model = None
metrics_data = {}

def load_artifacts():
    global vectorizer, model, metrics_data
    vec_path = os.path.join(ARTIFACTS_DIR, "tfidf_vectorizer.pkl")
    model_path = os.path.join(ARTIFACTS_DIR, "spam_model.pkl")
    metrics_path = os.path.join(ARTIFACTS_DIR, "metrics.json")

    if os.path.exists(vec_path) and os.path.exists(model_path):
        with open(vec_path, "rb") as f:
            vectorizer = pickle.load(f)
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        print("[App] Model and Vectorizer loaded successfully into memory.")
    else:
        print("[App Warning] Serialized artifacts not found. Run pipeline/train.py first.")

    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics_data = json.load(f)

load_artifacts()

@app.route("/")
def index():
    return render_template("index.html")

def _score_message(message: str):
    cleaned = clean_text(message)
    features = vectorizer.transform([cleaned])
    probabilities = model.predict_proba(features)[0]
    spam_prob = float(probabilities[1])
    is_spam = spam_prob >= 0.50
    confidence = spam_prob if is_spam else float(probabilities[0])

    # Token-level explainability from MultinomialNB log probabilities
    top_tokens = []
    if hasattr(model, "feature_log_prob_") and hasattr(vectorizer, "get_feature_names_out"):
        names = vectorizer.get_feature_names_out()
        nz_cols = features.nonzero()[1]
        log_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        scored_toks = [
            {"token": str(names[c]), "spam_log_odds": round(float(log_diff[c] * features[0, c]), 4)}
            for c in nz_cols
        ]
        scored_toks.sort(key=lambda x: abs(x["spam_log_odds"]), reverse=True)
        top_tokens = scored_toks[:5]

    return {
        "message": message,
        "prediction": "SPAM" if is_spam else "HAM",
        "is_spam": is_spam,
        "confidence_percentage": round(confidence * 100, 2),
        "spam_probability": round(spam_prob, 4),
        "top_tokens": top_tokens,
    }


@app.route("/predict", methods=["POST"])
@limiter.limit("100 per minute")
def predict():
    start_time = time.perf_counter()
    data = request.get_json() or {}
    message = str(data.get("message", "")).strip()

    if not message:
        return jsonify({"error": "Message field is required."}), 400
    if len(message) > 5000:
        return jsonify({"error": "Message exceeds 5000 character limit."}), 400
    if not vectorizer or not model:
        return jsonify({"error": "Model not loaded. Please train the pipeline first."}), 503

    result = _score_message(message)
    result["latency_ms"] = round((time.perf_counter() - start_time) * 1000, 2)
    return jsonify(result)


@app.route("/predict/batch", methods=["POST"])
@limiter.limit("30 per minute")
def predict_batch():
    start_time = time.perf_counter()
    data = request.get_json() or {}
    messages = data.get("messages", [])
    if not isinstance(messages, list) or not messages or len(messages) > 50:
        return jsonify({"error": "Provide a non-empty 'messages' array (max 50 items)."}), 400
    if not vectorizer or not model:
        return jsonify({"error": "Model not loaded. Please train the pipeline first."}), 503

    results = [_score_message(str(m).strip()[:5000]) for m in messages if str(m).strip()]
    return jsonify({
        "count": len(results),
        "results": results,
        "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
    })

@app.route("/metrics", methods=["GET"])
def get_metrics():
    return jsonify(metrics_data)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=os.getenv("FLASK_DEBUG", "false").lower() == "true")
