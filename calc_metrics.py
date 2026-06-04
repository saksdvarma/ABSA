import json
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

results = []
with open('qwen25_15b_full_super_optimized_checkpoint.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        results.append(json.loads(line))

y_true = [r['true'] for r in results]
y_pred = [r['pred'] for r in results]

acc = accuracy_score(y_true, y_pred)
prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)

metrics = {
    'model_name': 'Qwen/Qwen2.5-1.5B-Instruct',
    'accuracy': round(float(acc), 4),
    'weighted_f1': round(float(f1), 4),
    'rows_evaluated': len(results),
    'note': 'Evaluated on a ~10.8k sample of the test set for portfolio benchmarking'
}

with open('qwen25_benchmark_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"Rows: {len(results)}, Acc: {acc:.4f}, F1: {f1:.4f}")
