from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "messages.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "naive_bayes_model.joblib"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.joblib"


def load_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    dataframe = pd.read_csv(dataset_path)
    expected_columns = {"text", "label"}
    if set(dataframe.columns) != expected_columns:
        raise ValueError("Dataset must contain exactly two columns: 'text' and 'label'.")

    dataframe["text"] = dataframe["text"].fillna("").astype(str).str.strip()
    dataframe["label"] = dataframe["label"].fillna("").astype(str).str.strip().str.lower()
    dataframe = dataframe[dataframe["text"] != ""].copy()

    valid_labels = {"spam", "ham"}
    invalid_labels = set(dataframe["label"].unique()) - valid_labels
    if invalid_labels:
        raise ValueError(f"Unexpected labels found in dataset: {sorted(invalid_labels)}")

    if len(dataframe) < 80:
        raise ValueError("Dataset must contain at least 80 labeled examples.")

    return dataframe


def create_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        stop_words=None,
        ngram_range=(1, 2),
        max_features=None,
        sublinear_tf=True,
    )


def compute_top_spam_tokens(vectorizer: TfidfVectorizer, model: MultinomialNB, top_n: int = 10) -> list[str]:
    feature_names = vectorizer.get_feature_names_out()
    class_list = model.classes_.tolist()
    spam_index = class_list.index("spam")
    ham_index = class_list.index("ham")
    score_gap = model.feature_log_prob_[spam_index] - model.feature_log_prob_[ham_index]
    top_indices = score_gap.argsort()[::-1][:top_n]
    return feature_names[top_indices].tolist()


def train_and_save_model() -> dict:
    dataframe = load_dataset()

    x_train, x_test, y_train, y_test = train_test_split(
        dataframe["text"],
        dataframe["label"],
        test_size=0.2,
        random_state=42,
        stratify=dataframe["label"],
    )

    vectorizer = create_vectorizer()
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)

    model = MultinomialNB(alpha=0.5)
    model.fit(x_train_tfidf, y_train)

    predictions = model.predict(x_test_tfidf)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    metadata = {
        "algorithm": "TF-IDF + Multinomial Naive Bayes",
        "dataset_size": int(len(dataframe)),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "accuracy": round(float(accuracy), 4),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "top_spam_tokens": compute_top_spam_tokens(vectorizer, model),
        "report": {
            "ham_precision": round(float(report["ham"]["precision"]), 4),
            "ham_recall": round(float(report["ham"]["recall"]), 4),
            "spam_precision": round(float(report["spam"]["precision"]), 4),
            "spam_recall": round(float(report["spam"]["recall"]), 4),
        },
    }
    joblib.dump(metadata, METADATA_PATH)
    return metadata


def main() -> None:
    metadata = train_and_save_model()
    print("Training complete.")
    print(f"Dataset size: {metadata['dataset_size']} messages")
    print(f"Train/Test split: {metadata['train_size']} / {metadata['test_size']}")
    print(f"Accuracy: {metadata['accuracy'] * 100:.2f}%")
    print("Saved files:")
    print(f"- {MODEL_PATH.name}")
    print(f"- {VECTORIZER_PATH.name}")
    print(f"- {METADATA_PATH.name}")


if __name__ == "__main__":
    main()
