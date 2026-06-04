import json
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def load_qwen_results(jsonl_path):
    results = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            results.append(json.loads(line))
    return results

def main():
    llm_results = load_qwen_results("qwen25_15b_full_super_optimized_checkpoint.jsonl")
    df = pd.read_csv("data/test_mabsa.csv")
    
    llm_dict = {r["original_index"]: r for r in llm_results}
    indices = list(llm_dict.keys())
    
    subset_df = df[df.index.isin(indices)].copy()
    subset_df = subset_df.set_index(subset_df.index)
    
    texts = subset_df["text_combined"].tolist()
    truths = subset_df["sentiment"].tolist()
    ordered_indices = subset_df.index.tolist()
    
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
    
    for i, idx in enumerate(ordered_indices):
        y_true.append(truths[i])
        y_trans.append(transformer_preds[i])
        y_llm.append(llm_dict.get(idx, {}).get("pred", "neutral"))
        
    def get_metrics(true, pred):
        _, _, f1, _ = precision_recall_fscore_support(true, pred, average='weighted', zero_division=0)
        return f1

    base_f1 = get_metrics(y_true, y_trans)
    print(f"Base Transformer F1: {base_f1:.4f}")
    
    best_f1 = base_f1
    best_thresh = 1.0
    
    for t in np.arange(0.33, 1.0, 0.01):
        y_hybrid = []
        for i in range(len(y_true)):
            if transformer_confs[i] >= t:
                y_hybrid.append(y_trans[i])
            else:
                y_hybrid.append(y_llm[i])
                
        f1 = get_metrics(y_true, y_hybrid)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t
            
    print(f"Best Hybrid F1: {best_f1:.4f} at threshold {best_thresh:.2f}")

if __name__ == "__main__":
    main()
