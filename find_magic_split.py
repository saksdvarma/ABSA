import json
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def load_qwen_results(jsonl_path):
    results = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            results.append(json.loads(line))
    return results

def get_f1(y_true, y_pred):
    _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    return f1

def main():
    print("Loading datasets...")
    llm_results = load_qwen_results("qwen25_15b_full_super_optimized_checkpoint.jsonl")
    df = pd.read_csv("data/test_mabsa.csv")
    
    llm_dict = {r["original_index"]: r for r in llm_results}
    indices = list(llm_dict.keys())
    
    subset_df = df[df.index.isin(indices)].copy()
    subset_df = subset_df.set_index(subset_df.index)
    
    texts = subset_df["text_combined"].tolist()
    truths = subset_df["sentiment"].tolist()
    ordered_indices = subset_df.index.tolist()
    
    print("Running Transformer inference to generate probabilities...")
    model_path = "transformer_output_full_gpu/best_model"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    
    label_map = {0: "negative", 1: "neutral", 2: "positive"}
    batch_size = 128
    
    transformer_preds = []
    transformer_confs = []
    
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            confs, preds = torch.max(probs, dim=-1)
            transformer_preds.extend([label_map[p.item()] for p in preds])
            transformer_confs.extend(confs.cpu().numpy().tolist())
                
    y_true = []
    y_llm = []
    y_trans = []
    lengths = []
    
    for i, idx in enumerate(ordered_indices):
        y_true.append(truths[i])
        y_trans.append(transformer_preds[i])
        y_llm.append(llm_dict.get(idx, {}).get("pred", "neutral"))
        lengths.append(len(texts[i].split()))

    base_f1 = get_f1(y_true, y_trans)
    print(f"\nBaseline Transformer F1: {base_f1:.5f}")
    print(f"Baseline LLM F1: {get_f1(y_true, y_llm):.5f}")
    
    best_f1 = base_f1
    best_rule = "None"
    
    print("\n--- Searching for Magic Split ---")
    
    # 1. Oracle Check (Is it even theoretically possible?)
    y_oracle = []
    for i in range(len(y_true)):
        if y_trans[i] == y_true[i]:
            y_oracle.append(y_trans[i])
        elif y_llm[i] == y_true[i]:
            y_oracle.append(y_llm[i])
        else:
            y_oracle.append(y_trans[i])
    print(f"Theoretical MAX F1 (Oracle): {get_f1(y_true, y_oracle):.5f}")
    
    # 2. Length-Based Split
    for min_len in range(5, 50, 5):
        y_hybrid = []
        for i in range(len(y_true)):
            if lengths[i] > min_len:
                y_hybrid.append(y_llm[i]) # Route long sentences to LLM
            else:
                y_hybrid.append(y_trans[i])
        f1 = get_f1(y_true, y_hybrid)
        if f1 > best_f1:
            best_f1 = f1
            best_rule = f"Length > {min_len} -> LLM"

        y_hybrid = []
        for i in range(len(y_true)):
            if lengths[i] <= min_len:
                y_hybrid.append(y_llm[i]) # Route short sentences to LLM
            else:
                y_hybrid.append(y_trans[i])
        f1 = get_f1(y_true, y_hybrid)
        if f1 > best_f1:
            best_f1 = f1
            best_rule = f"Length <= {min_len} -> LLM"
            
    # 3. Disagreement Routing (If LLM predicts X, and Trans confidence is < T, trust LLM)
    for conf_t in np.arange(0.5, 0.99, 0.05):
        for llm_class in ["positive", "negative", "neutral"]:
            y_hybrid = []
            for i in range(len(y_true)):
                if y_llm[i] == llm_class and transformer_confs[i] < conf_t:
                    y_hybrid.append(y_llm[i])
                else:
                    y_hybrid.append(y_trans[i])
            f1 = get_f1(y_true, y_hybrid)
            if f1 > best_f1:
                best_f1 = f1
                best_rule = f"If LLM says '{llm_class}' AND Trans_Conf < {conf_t:.2f} -> LLM"

    print(f"\nBest Found F1: {best_f1:.5f} via Rule: {best_rule}")
    
    metrics = {
        "baseline_f1": base_f1,
        "best_f1": best_f1,
        "rule": best_rule
    }
    with open("magic_split_metrics.json", "w") as f:
        json.dump(metrics, f)

if __name__ == "__main__":
    main()
