import json
import matplotlib.pyplot as plt
import numpy as np

# Apply a professional style
plt.style.use('seaborn-v0_8-whitegrid')

# 1. Model Comparison Chart
models = ['TF-IDF Baseline', 'Qwen 2.5 (Zero-Shot)', 'DistilBERT', 'XLM-RoBERTa (SOTA)']
accuracy = [67.3, 74.6, 82.4, 86.5]
f1_scores = [69.9, 76.1, 81.6, 85.9]

x = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, accuracy, width, label='Accuracy (%)', color='#2c3e50')
rects2 = ax.bar(x + width/2, f1_scores, width, label='Weighted F1 (%)', color='#18bc9c')

ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
ax.set_title('Final Model Performance Comparison on M-ABSA Test Set', fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11, fontweight='bold')
ax.legend(fontsize=11)
ax.set_ylim(50, 100)

for rect in rects1 + rects2:
    height = rect.get_height()
    ax.annotate(f'{height:.1f}',
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),  
                textcoords="offset points",
                ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# Parse trainer_state.json
try:
    with open('xlm_roberta_absa_output/checkpoint-31054/trainer_state.json', 'r') as f:
        data = json.load(f)
        
    steps = []
    loss = []
    
    eval_steps = []
    eval_accuracy = []
    eval_f1 = []
    
    for log in data['log_history']:
        if 'loss' in log and 'step' in log:
            steps.append(log['step'])
            loss.append(log['loss'])
        if 'eval_accuracy' in log and 'step' in log:
            eval_steps.append(log['step'])
            eval_accuracy.append(log['eval_accuracy'] * 100)
            eval_f1.append(log['eval_weighted_f1'] * 100)

    # 2. Training Loss Curve
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, loss, color='#e74c3c', linewidth=2, label='Training Loss')
    ax.set_xlabel('Training Steps', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cross-Entropy Loss', fontsize=12, fontweight='bold')
    ax.set_title('XLM-RoBERTa Convergence: Training Loss over Time', fontsize=14, fontweight='bold', pad=15)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig('training_loss_curve.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Eval Metrics Curve
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(eval_steps, eval_accuracy, color='#3498db', linewidth=2.5, marker='o', label='Eval Accuracy')
    ax.plot(eval_steps, eval_f1, color='#f39c12', linewidth=2.5, marker='s', label='Eval Weighted F1')
    ax.set_xlabel('Training Steps', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title('XLM-RoBERTa Performance: Evaluation Metrics over Time', fontsize=14, fontweight='bold', pad=15)
    ax.legend(fontsize=11)
    ax.set_ylim(83, 88) # Focus on the high-end variance
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('eval_metrics_curve.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("Successfully generated all 3 high-quality charts.")

except FileNotFoundError:
    print("Error: trainer_state.json not found.")
