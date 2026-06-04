import argparse
import json
import re
import time
import os
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from torch.utils.data import TensorDataset, DataLoader

LABELS = ["negative", "neutral", "positive"]
LABEL_RE = re.compile(r"\b(negative|neutral|positive)\b", re.IGNORECASE)

def build_messages(text_combined: str) -> list[dict]:
    return [
        {
            "role": "system",
            "content": "You are an ABSA sentiment classifier. Given the sentence with an [ASPECT] tag, classify the sentiment for that aspect. Return only one word from: positive, negative, neutral.",
        },
        {"role": "user", "content": f"Input: {text_combined}\nLabel:"},
    ]

def parse_label(generation: str) -> str | None:
    match = LABEL_RE.search(generation.lower())
    if not match:
        return None
    value = match.group(1).lower()
    return value if value in LABELS else None

@torch.inference_mode()
def run_zero_shot(
    model_name: str,
    eval_path: str,
    output_json: str,
    sample_size: int,
    seed: int,
    max_new_tokens: int,
    batch_size: int,
    load_in_4bit: bool = False,
    use_chat_template: bool = False,
):
    # 1. Load Data
    df = pd.read_csv(eval_path)
    df = df[df["sentiment"].isin(LABELS)][["text_combined", "sentiment"]].copy()
    if sample_size > 0 and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=seed).reset_index(drop=True)

    # Optimization: Bucketing
    print("Optimization: Sorting dataset by length (bucketing) to maximize throughput...")
    df["len_chars"] = df["text_combined"].str.len()
    df = df.sort_values("len_chars").reset_index(drop=True)

    checkpoint_file = output_json.replace(".json", "_checkpoint.jsonl")
    processed_indices = []
    results = []

    # Resume capability
    if os.path.exists(checkpoint_file):
        print(f"Resume: Found existing checkpoint {checkpoint_file}")
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                results.append(data)
                processed_indices.append(data["original_index"])
        print(f"Resume: Skipping {len(processed_indices)} already processed rows.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    bnb_config = None
    if load_in_4bit and device == "cuda":
        print("Enabling 4-bit quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    print(f"Loading model: {model_name} on {device}")
    model_kwargs = {
        "quantization_config": bnb_config,
        "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
        "device_map": "auto" if device == "cuda" else None,
        "trust_remote_code": True,
        "attn_implementation": "sdpa" if device == "cuda" else "eager"
    }
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    is_encoder_decoder = bool(getattr(config, "is_encoder_decoder", False))

    if is_encoder_decoder:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **model_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    start_time = time.time()
    total = len(df)
    
    # Pre-calculate prompts only for remaining rows
    remaining_df = df[~df.index.isin(processed_indices)].copy()
    if len(remaining_df) == 0:
        print("All rows processed.")
        return

    print("Phase 1: Pre-tokenizing all inputs into RAM to eliminate CPU bottleneck...")
    
    # We will tokenize in small chunks to avoid memory spikes, then concatenate into Tensors
    if use_chat_template and not is_encoder_decoder:
        prompts = [
            tokenizer.apply_chat_template(build_messages(t), tokenize=False, add_generation_prompt=True)
            for t in remaining_df["text_combined"]
        ]
    else:
        prompts = [
            f"Classify sentiment as positive, negative, or neutral for the aspect in: {t}\nLabel:" 
            for t in remaining_df["text_combined"]
        ]
        
    truths = remaining_df["sentiment"].tolist()
    original_indices = remaining_df.index.tolist()
    
    all_input_ids = []
    all_attention_masks = []
    
    chunk_size = 5000
    for i in tqdm(range(0, len(prompts), chunk_size), desc="Tokenizing chunks"):
        chunk = prompts[i:i+chunk_size]
        tok = tokenizer(chunk, padding=True, truncation=True, max_length=256, return_tensors="pt")
        all_input_ids.append(tok.input_ids)
        all_attention_masks.append(tok.attention_mask)
        
    print("Phase 1 Complete. Launching Phase 2: Hyper-Inference...")
    
    progress_bar = tqdm(total=total, desc=f"Evaluating {model_name}", unit="samples")
    progress_bar.update(len(processed_indices))
    
    for chunk_idx in range(len(all_input_ids)):
        input_ids = all_input_ids[chunk_idx]
        attention_mask = all_attention_masks[chunk_idx]
        
        # Calculate global indices for this chunk
        start_idx = chunk_idx * chunk_size
        end_idx = start_idx + len(input_ids)
        
        chunk_indices = original_indices[start_idx:end_idx]
        chunk_truths = truths[start_idx:end_idx]
        
        dataset = TensorDataset(input_ids, attention_mask)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        batch_start_idx = 0
        for batch_inputs, batch_masks in dataloader:
            batch_inputs = batch_inputs.to(device)
            batch_masks = batch_masks.to(device)
            
            try:
                output_ids = model.generate(
                    input_ids=batch_inputs,
                    attention_mask=batch_masks,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True
                )

                if not is_encoder_decoder:
                    output_ids = output_ids[:, batch_inputs.shape[1]:]

                decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
                
                with open(checkpoint_file, "a", encoding="utf-8") as f:
                    for i, generated_text in enumerate(decoded):
                        global_i = batch_start_idx + i
                        label = parse_label(generated_text.strip()) or "neutral"
                        res = {
                            "original_index": chunk_indices[global_i],
                            "true": chunk_truths[global_i],
                            "pred": label
                        }
                        results.append(res)
                        f.write(json.dumps(res) + "\n")

                progress_bar.update(len(batch_inputs))
                batch_start_idx += len(batch_inputs)
                
            except Exception as e:
                print(f"\nError in batch: {e}")
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                continue

    progress_bar.close()

    y_true = [r["true"] for r in results]
    y_pred = [r["pred"] for r in results]
    
    accuracy = accuracy_score(y_true, y_pred)
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    elapsed = time.time() - start_time
    metrics = {
        "model_name": model_name,
        "accuracy": round(float(accuracy), 4),
        "weighted_f1": round(float(f1_w), 4),
        "runtime_sec": round(float(elapsed), 2),
        "avg_throughput": round(float(len(results) / elapsed), 2) if elapsed > 0 else 0
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved final metrics to {output_json}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--eval-path", default="data/test_mabsa.csv")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--sample-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256) # Increased batch size
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--use-chat-template", action="store_true")
    args = parser.parse_args()

    run_zero_shot(
        model_name=args.model_name,
        eval_path=args.eval_path,
        output_json=args.output_json,
        sample_size=args.sample_size,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        load_in_4bit=args.load_in_4bit,
        use_chat_template=args.use_chat_template,
    )

if __name__ == "__main__":
    main()
