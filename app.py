from __future__ import annotations

from typing import Any

import joblib
from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from train_model import (
    METADATA_PATH,
    MODEL_PATH,
    VECTORIZER_PATH,
    train_and_save_model,
)

app = Flask(__name__)

MODEL_BUNDLE: dict[str, Any] = {"model": None, "vectorizer": None, "metadata": None}
BOOT_MESSAGE: dict[str, str] = {"type": "info", "text": ""}
DISPLAY_STOPWORDS = ENGLISH_STOP_WORDS.union({"amp", "pm", "am"})


def model_files_exist() -> bool:
    return all(path.exists() for path in (MODEL_PATH, VECTORIZER_PATH, METADATA_PATH))


def load_model_bundle() -> dict[str, Any]:
    return {
        "model": joblib.load(MODEL_PATH),
        "vectorizer": joblib.load(VECTORIZER_PATH),
        "metadata": joblib.load(METADATA_PATH),
    }


def ensure_model_ready() -> bool:
    global MODEL_BUNDLE, BOOT_MESSAGE

    if model_files_exist():
        try:
            MODEL_BUNDLE = load_model_bundle()
            if not BOOT_MESSAGE["text"]:
                BOOT_MESSAGE = {
                    "type": "success",
                    "text": "Model artifacts are ready for local predictions.",
                }
            return True
        except Exception as exc:  # pragma: no cover - defensive fallback
            BOOT_MESSAGE = {
                "type": "error",
                "text": f"Existing model files could not be loaded: {exc}",
            }

    try:
        metadata = train_and_save_model()
        MODEL_BUNDLE = load_model_bundle()
        BOOT_MESSAGE = {
            "type": "success",
            "text": (
                "Model files were missing, so the application trained them "
                "automatically."
            ),
        }
        MODEL_BUNDLE["metadata"] = metadata
        return True
    except Exception as exc:
        MODEL_BUNDLE = {"model": None, "vectorizer": None, "metadata": None}
        BOOT_MESSAGE = {
            "type": "error",
            "text": f"Model is unavailable. Training failed with: {exc}",
        }
        return False


def get_class_index(label: str) -> int:
    classes = MODEL_BUNDLE["model"].classes_.tolist()
    return classes.index(label)


def is_presentable_feature(term: str) -> bool:
    tokens = term.lower().split()
    meaningful_tokens = [
        token for token in tokens if token.isalpha() and token not in DISPLAY_STOPWORDS and len(token) > 2
    ]
    return bool(meaningful_tokens)


def extract_top_features(message_vector, predicted_label: str, top_n: int = 6) -> list[dict[str, Any]]:
    vectorizer = MODEL_BUNDLE["vectorizer"]
    model = MODEL_BUNDLE["model"]

    if message_vector.nnz == 0:
        return []

    feature_names = vectorizer.get_feature_names_out()
    row = message_vector.tocoo()
    ham_index = get_class_index("ham")
    spam_index = get_class_index("spam")

    if predicted_label == "spam":
        class_difference = model.feature_log_prob_[spam_index] - model.feature_log_prob_[ham_index]
        label_name = "Suspicious signal"
    else:
        class_difference = model.feature_log_prob_[ham_index] - model.feature_log_prob_[spam_index]
        label_name = "Helpful normal signal"

    feature_scores: list[dict[str, Any]] = []
    for column_index, tfidf_value in zip(row.col, row.data):
        feature_name = feature_names[column_index]
        if not is_presentable_feature(feature_name):
            continue

        contribution = float(tfidf_value * class_difference[column_index])
        if contribution <= 0:
            continue

        feature_scores.append(
            {
                "term": feature_name,
                "score": round(contribution, 4),
                "tfidf": round(float(tfidf_value), 4),
                "kind": label_name,
            }
        )

    if not feature_scores:
        fallback_features = []
        for column_index, tfidf_value in zip(row.col, row.data):
            feature_name = feature_names[column_index]
            if not is_presentable_feature(feature_name):
                continue

            fallback_features.append(
                {
                    "term": feature_name,
                    "score": round(float(tfidf_value), 4),
                    "tfidf": round(float(tfidf_value), 4),
                    "kind": "Observed term",
                }
            )
        feature_scores = fallback_features

    feature_scores.sort(key=lambda item: item["score"], reverse=True)
    top_features = feature_scores[:top_n]
    max_score = max(item["score"] for item in top_features) if top_features else 1.0

    for item in top_features:
        item["relative_pct"] = round((item["score"] / max_score) * 100, 1) if max_score else 0.0

    return top_features


def build_explanation(predicted_label: str, confidence: float, top_features: list[dict[str, Any]]) -> str:
    rounded_confidence = round(confidence * 100, 1)

    if top_features:
        feature_text = ", ".join(f"'{item['term']}'" for item in top_features[:3])
    else:
        feature_text = "general wording patterns"

    if predicted_label == "spam":
        return (
            f"The message was classified as spam with {rounded_confidence}% confidence "
            f"because the model found promotional, urgent, or reward-driven terms such "
            f"as {feature_text}. TF-IDF highlighted those words, and Naive Bayes gave "
            f"more probability to the spam class."
        )

    return (
        f"The message was classified as not spam with {rounded_confidence}% confidence "
        f"because it looks closer to everyday communication than advertising or scam "
        f"language. Features such as {feature_text} supported the ham class."
    )


def analyze_message(message: str) -> dict[str, Any]:
    vectorizer = MODEL_BUNDLE["vectorizer"]
    model = MODEL_BUNDLE["model"]

    message_vector = vectorizer.transform([message])
    probabilities = model.predict_proba(message_vector)[0]
    predicted_label = model.predict(message_vector)[0]

    ham_probability = float(probabilities[get_class_index("ham")])
    spam_probability = float(probabilities[get_class_index("spam")])
    confidence = max(ham_probability, spam_probability)

    top_features = extract_top_features(message_vector, predicted_label=predicted_label)
    explanation = build_explanation(predicted_label, confidence, top_features)

    return {
        "label": predicted_label,
        "prediction": "Spam" if predicted_label == "spam" else "Not Spam",
        "confidence": round(confidence * 100, 2),
        "spam_probability": round(spam_probability * 100, 2),
        "ham_probability": round(ham_probability * 100, 2),
        "top_features": top_features,
        "explanation": explanation,
        "message_length": len(message),
    }


@app.route("/")
def index():
    if MODEL_BUNDLE["model"] is None:
        ensure_model_ready()

    metadata = MODEL_BUNDLE.get("metadata") or {}
    return render_template(
        "index.html",
        model_info=metadata,
        boot_message=BOOT_MESSAGE,
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or request.form.to_dict()
    message = (payload.get("message") or "").strip()

    if not message:
        return jsonify({"error": "Please enter a message before running the analysis."}), 400

    if not ensure_model_ready():
        return jsonify({"error": BOOT_MESSAGE["text"]}), 500

    result = analyze_message(message)
    return jsonify(result)


@app.route("/health", methods=["GET"])
def health():
    if MODEL_BUNDLE["model"] is None:
        ensure_model_ready()

    metadata = MODEL_BUNDLE.get("metadata") or {}
    return jsonify(
        {
            "status": "ok" if MODEL_BUNDLE["model"] is not None else "degraded",
            "model_ready": MODEL_BUNDLE["model"] is not None,
            "dataset_size": metadata.get("dataset_size"),
            "accuracy": metadata.get("accuracy"),
        }
    )


if __name__ == "__main__":
    ensure_model_ready()
    app.run(debug=True)
