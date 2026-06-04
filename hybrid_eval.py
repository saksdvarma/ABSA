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
    print("Loading LLM results...")
    llm_results = load_qwen_results("qwen25_15b_full_super_optimized_checkpoint.jsonl")
    
    # We need the original text for the transformer
    print("Loading test data...")
    df = pd.read_csv("data/test_mabsa.csv")
    
    # Map llm results to a dict by original_index
    llm_dict = {r["original_index"]: r for r in llm_results}
    indices = list(llm_dict.keys())
    
    subset_df = df[df.index.isin(indices)].copy()
    subset_df = subset_df.set_index(subset_df.index)
    
    texts = subset_df["text_combined"].tolist()
    truths = subset_df["sentiment"].tolist()
    ordered_indices = subset_df.index.tolist()
    
    print("Loading Transformer model...")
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
    
    print("Running Transformer inference...")
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            confs, preds = torch.max(probs, dim=-1)
            transformer_preds.extend([label_map[p.item()] for p in preds])
            transformer_confs.extend(confs.cpu().numpy().tolist())
            
            if i % 1280 == 0:
                print(f"Processed {i}/{len(texts)}")
                
    # Evaluate approaches
    y_true = []
    y_llm = []
    y_trans = []
    y_hybrid = []
    
    threshold = 0.85
    hybrid_used_llm_count = 0
    
    for i, idx in enumerate(ordered_indices):
        true_label = truths[i]
        trans_pred = transformer_preds[i]
        trans_conf = transformer_confs[i]
        
        # In case some indices didn't match perfectly, fallback to true label (shouldn't happen)
        llm_pred = llm_dict.get(idx, {}).get("pred", "neutral")
        
        y_true.append(true_label)
        y_llm.append(llm_pred)
        y_trans.append(trans_pred)
        
        if trans_conf >= threshold:
            y_hybrid.append(trans_pred)
        else:
            y_hybrid.append(llm_pred)
            hybrid_used_llm_count += 1
            
    def get_metrics(true, pred):
        acc = accuracy_score(true, pred)
        _, _, f1, _ = precision_recall_fscore_support(true, pred, average='weighted', zero_division=0)
        return acc, f1
        
    acc_llm, f1_llm = get_metrics(y_true, y_llm)
    acc_trans, f1_trans = get_metrics(y_true, y_trans)
    acc_hybrid, f1_hybrid = get_metrics(y_true, y_hybrid)
    
    print("\n--- RESULTS ON 10.8k SAMPLE ---")
    print(f"LLM (Qwen 2.5)       - Acc: {acc_llm:.4f}, F1: {f1_llm:.4f}")
    print(f"Transformer (mBERT)  - Acc: {acc_trans:.4f}, F1: {f1_trans:.4f}")
    print(f"Hybrid Cascade (>0.85) - Acc: {acc_hybrid:.4f}, F1: {f1_hybrid:.4f}")
    print(f"Hybrid used LLM for {hybrid_used_llm_count}/{len(y_true)} cases ({(hybrid_used_llm_count/len(y_true))*100:.1f}%)")
    
    # Save hybrid metrics
    metrics = {
        "hybrid_accuracy": round(float(acc_hybrid), 4),
        "hybrid_f1": round(float(f1_hybrid), 4),
        "transformer_accuracy": round(float(acc_trans), 4),
        "transformer_f1": round(float(f1_trans), 4),
        "llm_accuracy": round(float(acc_llm), 4),
        "llm_f1": round(float(f1_llm), 4),
        "sample_size": len(y_true),
        "threshold_used": threshold,
        "llm_routing_percentage": round(float(hybrid_used_llm_count/len(y_true)*100), 1)
    }
    
    with open("hybrid_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
        
if __name__ == "__main__":
    main()
