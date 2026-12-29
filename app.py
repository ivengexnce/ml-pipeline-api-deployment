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
CORS(app)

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

@app.route("/predict", methods=["POST"])
@limiter.limit("100 per minute")
def predict():
    start_time = time.time()
    data = request.get_json() or {}
    message = data.get("message", "").strip()

    if not message:
        return jsonify({"error": "Message field is required."}), 400

    if not vectorizer or not model:
        return jsonify({"error": "Model not loaded. Please train the pipeline first."}), 503

    # Pipeline transform & prediction
    cleaned = clean_text(message)
    features = vectorizer.transform([cleaned])
    probabilities = model.predict_proba(features)[0]
    
    # 0 = Ham, 1 = Spam
    spam_prob = float(probabilities[1])
    is_spam = spam_prob >= 0.50
    confidence = spam_prob if is_spam else float(probabilities[0])
    latency_ms = round((time.time() - start_time) * 1000, 2)

    return jsonify({
        "message": message,
        "prediction": "SPAM" if is_spam else "HAM",
        "is_spam": is_spam,
        "confidence_percentage": round(confidence * 100, 2),
        "spam_probability": round(spam_prob, 4),
        "latency_ms": latency_ms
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
    app.run(host="0.0.0.0", port=5000, debug=True)
