# 🗣️ Multilingual Aspect-Based Sentiment Analysis (M-ABSA) Pipeline

Aspect-Based Sentiment Analysis (ABSA) is a fine-grained natural language processing task that aims to identify aspect terms within a text and determine the sentiment associated with each term. This project implements a comprehensive, reproducible, and optimized machine learning pipeline utilizing the massive **M-ABSA (2025)** dataset—comprising **438,342 annotated samples** across **21 languages** and **7 domains**.

This study evaluates and directly compares four distinct paradigms: a TF-IDF statistical baseline, zero-shot Large Language Models (LLMs), and fine-tuned multilingual Transformers (mBERT/DistilBERT and XLM-RoBERTa). 

---

## 🌍 Real-World Impact
Traditional document- or sentence-level sentiment analysis fails to capture multi-attribute expressions. For instance, in a review stating, *"The food was delicious, but the service was terrible,"* a standard model yields an ambiguous net-neutral classification. M-ABSA addresses this by extracting granular triplets: `(Aspect Term, Aspect Category, Sentiment Polarity)`. Solving this at scale across 21 languages enables globalized digital platforms to extract nuanced consumer feedback, detect localized product issues, and build culture-aware recommendation engines.

---

## 📊 Definitive 126k Benchmark Results

All evaluations were executed on a held-out test set of **126,555 samples** to ensure a rigorous, apples-to-apples performance comparison.

| Model Architecture | Parameter Scale | Test Accuracy | Weighted F1 Score | Throughput / Speed |
| :--- | :--- | :--- | :--- | :--- |
| **TF-IDF + Logistic Regression** | — | `67.32%` | `0.6986` | Instant |
| **Qwen 2.5 Instruct (Zero-Shot)** | 1.5B | `74.56%` | `0.7608` | ~8 samples/sec (GPU) |
| **mBERT / DistilBERT (Fine-Tuned)**| 135M | `82.45%` | `0.8162` | ~50 samples/sec (GPU) |
| **XLM-RoBERTa (Fine-Tuned)** | **270M** | **`86.50%`** | **`0.8593`** | **~219 samples/sec (GPU)** |

### Key Findings
- **Domain & Language Generalization**: Fine-tuned contextual embeddings significantly outperformed general-purpose causal LLMs on domain-specific classification. The fine-tuned **XLM-RoBERTa-base** achieved a **+11.37% absolute improvement in F1-score** over the zero-shot LLM.
- **Inference Efficiency**: In addition to accuracy gains, XLM-RoBERTa achieved an evaluation throughput of over 219 samples per second, making it **27x faster** than the zero-shot LLM pipeline.

---

## 📈 Visualizations and Analysis

### 1. Class Distribution Imbalance
Exploratory data analysis revealed a heavy skew toward positive reviews (~71% positive, ~20% negative, and ~9% neutral). This imbalance presented a high risk of model bias and gradient collapse.

<p align="center">
  <img src="sentiment_distribution.png" alt="Sentiment Distribution" width="45%"/>
  <img src="top_aspects.png" alt="Top Aspect Terms" width="45%"/>
</p>

### 2. Model Performance Comparisons
Our empirical training runs demonstrate the clear superiority of task-specific transformer fine-tuning over statistical models and zero-shot reasoning.

<p align="center">
  <img src="Final_Submission/model_comparison.png" alt="Model Comparison" width="60%"/>
</p>

---

## 🧠 Scientific Challenge: Mitigating Majority-Class Collapse

During the experimental phase, we attempted to fine-tune `microsoft/mdeberta-v3-base` on the unbalanced corpus. Despite the model's capacity, it suffered a catastrophic **majority-class collapse**, defaulting to a flat 71.0% accuracy—matching the background distribution of the "positive" class. The model failed to acquire semantic representation, resolving to guess the majority class to minimize loss.

### The Mitigation Strategy
To address this gradient instability on a highly skewed multilingual dataset, we transitioned to **XLM-RoBERTa-base** and implemented the following optimizations during fine-tuning:
1. **Conservative Learning Rate**: Dropped the peak learning rate to `1e-5` to avoid destructive gradient updates in the early epochs.
2. **Warmup Steps Scheduler**: Implemented a mandatory 10% linear warmup phase (1,000 steps) to allow weight adjustments to stabilize before applying full learning rate gradients.
3. **Mixed Precision (bf16)**: Standardized on bfloat16 mixed precision to maintain dynamic numerical range, preventing underflow of small gradients.

These adaptations prevented collapse and successfully unlocked the **86.50% test accuracy**.

<p align="center">
  <img src="Final_Submission/training_loss_curve.png" alt="Training Loss Curve" width="60%"/>
</p>

---

## ⚙️ Tech Stack & Architecture
- **Frameworks**: PyTorch, Hugging Face Transformers, Datasets, Scikit-Learn
- **Core Models**: `xlm-roberta-base`, `distilbert-base-multilingual-cased`, `Qwen/Qwen2.5-1.5B-Instruct`
- **Visualization**: Matplotlib, Seaborn
- **Language**: Python 3.10+
- **Compute Target**: Nvidia CUDA (Optimized for RTX GPU acceleration)

---

## 📁 Repository Structure
- `data_manager.py`: Automated fetching and pre-processing pipeline for the HF M-ABSA dataset.
- `train_baseline.py`: TF-IDF vectorization and Logistic Regression baseline training script.
- `train_llm.py`: End-to-end Hugging Face fine-tuning pipeline for DistilBERT and XLM-RoBERTa.
- `eval_llm_zero_shot.py`: Batch-inference script for evaluating large causal LLMs (like Qwen 2.5) with GPU optimizations.
- `run_pipeline.py`: Master orchestrator script to execute the preprocessing and training tracks.
- `Final_Submission/`: Contains LaTeX academic report sources and final analytical plots.

---

## 🛠️ Quickstart

### 1. Environment Setup
```bash
# Clone the repository and navigate to the project root
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Preprocess Data and Run Baseline Track
```bash
# Downloads M-ABSA and trains the TF-IDF statistical baseline
python run_pipeline.py
```

### 3. Run Transformer Fine-Tuning Track
```bash
# Runs the Hugging Face Trainer pipeline for XLM-RoBERTa
python run_pipeline.py --run-llm
```

### 4. Run Zero-Shot LLM Evaluation
```bash
# Executes batched zero-shot LLM inference on the test split
python eval_llm_zero_shot.py --model-name Qwen/Qwen2.5-1.5B-Instruct --batch-size 32
```

---

## 📄 Academic References
1. Pontiki, M., et al. (2014). *SemEval-2014 Task 4: Aspect Based Sentiment Analysis.* Proceedings of SemEval.
2. Sun, C., et al. (2019). *Utilizing BERT for Aspect-Based Sentiment Analysis via Constructing Auxiliary Sentence.* Proceedings of NAACL-HLT.
3. Zhang, W., et al. (2023). *A Survey on Aspect-Based Sentiment Analysis: Tasks, Methods, and Challenges.* IEEE Transactions on Knowledge and Data Engineering.
4. Wu, Y., et al. (2025). *M-ABSA: A Multilingual Dataset for Aspect-Based Sentiment Analysis.* Proceedings of EMNLP.
