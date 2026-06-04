import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support


def train_and_eval(
    train_path: str,
    test_path: str,
    max_features: int,
    max_iter: int,
    output_txt: str,
    output_json: str,
):
    print("Loading preprocessed data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_df["text_combined"] = train_df["text_combined"].fillna("")
    test_df["text_combined"] = test_df["text_combined"].fillna("")

    print(f"Train size: {len(train_df)}")
    print(f"Test size: {len(test_df)}")

    print("Vectorizing text with TF-IDF...")
    start_time = time.time()
    tfidf = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X_train = tfidf.fit_transform(train_df["text_combined"])
    X_test = tfidf.transform(test_df["text_combined"])
    y_train = train_df["sentiment"]
    y_test = test_df["sentiment"]
    vectorize_seconds = time.time() - start_time
    print(f"Vectorization complete ({vectorize_seconds:.2f}s)")

    print("Training Logistic Regression model...")
    start_time = time.time()
    model = LogisticRegression(max_iter=max_iter, class_weight="balanced", n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    train_seconds = time.time() - start_time
    print(f"Training complete ({train_seconds:.2f}s)")

    print("Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4)
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    summary = {
        "accuracy": round(float(accuracy), 4),
        "weighted_precision": round(float(precision_w), 4),
        "weighted_recall": round(float(recall_w), 4),
        "weighted_f1": round(float(f1_w), 4),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "vectorization_seconds": round(float(vectorize_seconds), 2),
        "training_seconds": round(float(train_seconds), 2),
        "max_features": int(max_features),
        "max_iter": int(max_iter),
    }

    print("\n--- Baseline Model Metrics (M-ABSA 2025) ---")
    print(f"Accuracy: {summary['accuracy']:.4f}")
    print(f"Weighted F1: {summary['weighted_f1']:.4f}")
    print("\nClassification Report:")
    print(report)

    with open(output_txt, "w", encoding="utf-8") as f:
        f.write("--- Baseline Model Metrics (M-ABSA 2025) ---\n")
        f.write(f"Accuracy: {summary['accuracy']:.4f}\n")
        f.write(f"Weighted F1: {summary['weighted_f1']:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(report)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to {output_txt} and {output_json}")


def main():
    parser = argparse.ArgumentParser(description="Train TF-IDF + Logistic Regression baseline on M-ABSA.")
    parser.add_argument("--train-path", default="data/train_mabsa.csv")
    parser.add_argument("--test-path", default="data/test_mabsa.csv")
    parser.add_argument("--max-features", type=int, default=20000)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--output-txt", default="baseline_results.txt")
    parser.add_argument("--output-json", default="baseline_metrics.json")
    args = parser.parse_args()

    Path(args.output_txt).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    train_and_eval(
        train_path=args.train_path,
        test_path=args.test_path,
        max_features=args.max_features,
        max_iter=args.max_iter,
        output_txt=args.output_txt,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
