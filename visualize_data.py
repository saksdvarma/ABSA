import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_data(merged_path: Path, train_path: Path, validation_path: Path, test_path: Path) -> pd.DataFrame:
    if merged_path.exists():
        return pd.read_csv(merged_path)
    frames = [pd.read_csv(train_path), pd.read_csv(validation_path), pd.read_csv(test_path)]
    return pd.concat(frames, ignore_index=True)


def generate_visualizations(
    merged_path: str,
    output_dir: str,
    train_path: str,
    validation_path: str,
    test_path: str,
):
    print("Loading data for visualization...")
    merged = Path(merged_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    df = load_data(merged, Path(train_path), Path(validation_path), Path(test_path))

    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x="sentiment", order=["positive", "negative", "neutral"], palette="viridis")
    plt.title("Sentiment Distribution in M-ABSA Dataset (Multilingual)")
    plt.ylabel("Count")
    plt.xlabel("Sentiment Polarity")
    sentiment_path = output / "sentiment_distribution.png"
    plt.savefig(sentiment_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved {sentiment_path}")

    plt.figure(figsize=(12, 8))
    top_aspects = df["aspect_term"].value_counts().head(15)
    sns.barplot(x=top_aspects.values, y=top_aspects.index, palette="magma")
    plt.title("Top 15 Most Frequent Aspect Terms")
    plt.xlabel("Frequency")
    plt.ylabel("Aspect Term")
    plt.tight_layout()
    aspect_path = output / "top_aspects.png"
    plt.savefig(aspect_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved {aspect_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate ABSA dataset visualizations.")
    parser.add_argument("--merged-path", default="data/full_mabsa_merged.csv")
    parser.add_argument("--train-path", default="data/train_mabsa.csv")
    parser.add_argument("--validation-path", default="data/validation_mabsa.csv")
    parser.add_argument("--test-path", default="data/test_mabsa.csv")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    generate_visualizations(
        merged_path=args.merged_path,
        output_dir=args.output_dir,
        train_path=args.train_path,
        validation_path=args.validation_path,
        test_path=args.test_path,
    )


if __name__ == "__main__":
    main()
