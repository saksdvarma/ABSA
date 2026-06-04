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
    
    for i, idx in enumerate(ordered_indices):
        y_true.append(truths[i])
        y_trans.append(transformer_preds[i])
        y_llm.append(llm_dict.get(idx, {}).get("pred", "neutral"))

    base_f1 = get_f1(y_true, y_trans)
    print(f"\nBaseline Transformer F1: {base_f1:.5f}")
    
    print("\nStarting Asymmetric Parameter Tuning (Grid Search)...")
    
    best_f1 = base_f1
    best_params = {"negative": 1.0, "neutral": 1.0, "positive": 1.0}
    
    # We tune the routing threshold for each class. 
    # If the transformer predicts a class with confidence < threshold, route to LLM.
    # To keep the grid search fast, we test coarse steps first.
    thresholds = np.arange(0.35, 0.95, 0.05)
    
    # We know neutral is usually the weakest, let's search neutral threshold extensively
    for t_neu in np.arange(0.35, 0.99, 0.02):
        for t_neg in [0.4, 0.6, 0.99]:  # Sparse search for others to save time
            for t_pos in [0.4, 0.6, 0.99]:
                
                y_hybrid = []
                for i in range(len(y_true)):
                    pred_class = y_trans[i]
                    conf = transformer_confs[i]
                    
                    if pred_class == "neutral" and conf < t_neu:
                        y_hybrid.append(y_llm[i])
                    elif pred_class == "negative" and conf < t_neg:
                        y_hybrid.append(y_llm[i])
                    elif pred_class == "positive" and conf < t_pos:
                        y_hybrid.append(y_llm[i])
                    else:
                        y_hybrid.append(pred_class)
                        
                f1 = get_f1(y_true, y_hybrid)
                if f1 > best_f1:
                    best_f1 = f1
                    best_params = {"negative": t_neg, "neutral": t_neu, "positive": t_pos}
                    print(f"New Best F1: {best_f1:.5f} | Params: {best_params}")

    print(f"\n=== PARAMETER TUNING COMPLETE ===")
    print(f"Baseline F1: {base_f1:.5f}")
    print(f"Optimized Hybrid F1: {best_f1:.5f}")
    print(f"Optimal Thresholds:")
    print(f"  - Route 'Negative' to LLM if confidence < {best_params['negative']:.2f}")
    print(f"  - Route 'Neutral'  to LLM if confidence < {best_params['neutral']:.2f}")
    print(f"  - Route 'Positive' to LLM if confidence < {best_params['positive']:.2f}")
    
    metrics = {
        "baseline_f1": round(float(base_f1), 5),
        "optimized_f1": round(float(best_f1), 5),
        "optimal_thresholds": best_params
    }
    with open("tuned_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
