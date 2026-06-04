import argparse
import ast
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm


SPLITS = ("train", "validation", "test")


def normalize_sentiment(sentiment_raw: str) -> str:
    sentiment = str(sentiment_raw).strip().lower()
    if sentiment in {"pos", "positive"}:
        return "positive"
    if sentiment in {"neg", "negative", "conflict"}:
        return "negative"
    if sentiment in {"neu", "neutral", "neutral "}:
        return "neutral"
    return sentiment


def build_samples(raw_data, split_name: str, max_rows: int | None = None) -> list[dict]:
    processed_samples: list[dict] = []

    iterator = raw_data if max_rows is None else raw_data.select(range(min(max_rows, len(raw_data))))
    for item in tqdm(iterator, desc=f"Processing {split_name}", unit="rows"):
        text_raw = item.get("text", "")
        if "####" not in text_raw:
            continue

        sentence, triplets_str = text_raw.split("####", 1)
        try:
            triplets = ast.literal_eval(triplets_str)
        except Exception:
            continue

        if not triplets:
            continue

        for triplet in triplets:
            if len(triplet) != 3:
                continue
            aspect_term, aspect_category, sentiment = triplet
            aspect_term = str(aspect_term).strip()
            processed_samples.append(
                {
                    "split": split_name,
                    "text_combined": f"{sentence.strip()} [ASPECT] {aspect_term}",
                    "aspect_term": aspect_term,
                    "aspect_category": str(aspect_category).strip(),
                    "sentiment": normalize_sentiment(sentiment),
                }
            )
    return processed_samples


def load_and_preprocess_mabsa(max_rows: int | None = None) -> dict[str, pd.DataFrame]:
    print("Loading M-ABSA dataset from Hugging Face...")
    dataset = load_dataset("Multilingual-NLP/M-ABSA")
    data_splits: dict[str, pd.DataFrame] = {}

    for split in SPLITS:
        raw_data = dataset[split]
        samples = build_samples(raw_data, split_name=split, max_rows=max_rows)
        data_splits[split] = pd.DataFrame(samples)
        print(f"{split}: {len(data_splits[split])} rows")

    return data_splits


def main():
    parser = argparse.ArgumentParser(description="Download and preprocess M-ABSA into CSV files.")
    parser.add_argument("--output-dir", default="data", help="Directory where CSV files will be written.")
    parser.add_argument(
        "--max-rows-per-split",
        type=int,
        default=None,
        help="Optional debug cap for each split before triplet expansion.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = load_and_preprocess_mabsa(max_rows=args.max_rows_per_split)
    merged_frames = []
    for split_name, frame in splits.items():
        split_path = output_dir / f"{split_name}_mabsa.csv"
        frame.to_csv(split_path, index=False)
        merged_frames.append(frame)
        print(f"Wrote {split_path}")

    merged = pd.concat(merged_frames, ignore_index=True)
    merged_path = output_dir / "full_mabsa_merged.csv"
    merged.to_csv(merged_path, index=False)
    print(f"Wrote {merged_path} ({len(merged)} rows total)")


if __name__ == "__main__":
    main()
