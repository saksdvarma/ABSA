# Final Project Draft: Multilingual Aspect-Based Sentiment Analysis

**Module 10: Draft Submission**

## Abstract
Aspect-Based Sentiment Analysis (ABSA) is a critical task in natural language processing that involves identifying specific aspect terms in text and classifying the sentiment polarities associated with them. This study explores the performance of a multilingual baseline model on the state-of-the-art M-ABSA (2025) dataset, which encompasses 21 languages and 7 diverse domains. We implement a baseline approach using TF-IDF vectorization and Logistic Regression to establish an initial performance benchmark. Preliminary results show a weighted F1-score of 70.0% and an accuracy of 67.3% across the entire multilingual corpus of 438,342 samples. This work serves as a foundational step toward future implementation of advanced transformer-based architectures for cross-lingual sentiment extraction, and highlights the challenges of traditional models in resolving neutral sentiments within complex, multi-element extraction tasks.

## 1. Introduction
In the era of globalized digital commerce, the volume of consumer-generated content—including reviews, social media posts, and support tickets—has reached unprecedented levels. While traditional sentiment analysis provides a high-level view of customer satisfaction, it often fails to capture individual attributes within a single review. For example, a customer might say, "The laptop's battery life is phenomenal, but the keyboard is poorly designed." A binary sentiment classifier would struggle to provide a meaningful score for such a text. Aspect-Based Sentiment Analysis (ABSA) addresses this by decomposing text into granular triplets: (Aspect Term, Aspect Category, Sentiment Polarity).

The scientific goal of this project is to evaluate the robustness of traditional NLP frameworks when applied to a massive, 21-language parallel corpus. By leveraging the recently released M-ABSA (2025) dataset, this project provides a benchmark that addresses the "English-centric" bias prevalent in earlier ABSA research. We aim to answer whether a shared multilingual feature space (via TF-IDF) is sufficient for a baseline understanding, or if deep contextual embeddings are the only path to cross-lingual reliability across diverse cultural and linguistic backgrounds.

## 2. Related Work (Literature Review)
The field of ABSA has evolved significantly over the last decade, transitioning from rule-based and lexicon-based models to modern deep neural architectures and Large Language Models (LLMs).

In the foundational paper **"SemEval-2014 Task 4: Aspect Based Sentiment Analysis," Pontiki et al. (2014)** established the primary benchmarks for the field. They introduced the Laptop and Restaurant datasets, which defined four core subtasks: Aspect Term Extraction (SB1), Aspect Term Polarity (SB2), Aspect Category Detection (SB3), and Aspect Category Polarity (SB4). The task saw significant interest, attracting 163 submissions from 32 teams. While groundbreaking, their work was criticized for its limited scale and lack of linguistic diversity. Our research builds on their task definition while expanding the scale by a factor of 100 and moving into a massive multilingual paradigm.

The transition to deep learning was significantly accelerated by **Sun et al. (2019)** in their paper **"Utilizing BERT for Aspect-Based Sentiment Analysis via Constructing Auxiliary Sentence."** They proposed a novel method of transforming ABSA into a sentence-pair classification task by constructing auxiliary sentences from aspect terms, using both Question-Answering (QA) and Natural Language Inference (NLI) like formats (e.g., "what do you think of the [aspect]?"). This allowed the model to leverage the deep bidirectional semantic knowledge and self-attention mechanisms of BERT to capture long-range dependencies between the aspect and the sentiment-bearing words. Their BERT-pair models consistently outperformed earlier architectures such as LSTMs and Memory Networks, setting a new state-of-the-art on the SemEval-2014 and SentiHood benchmarks.

Recent surveys have highlighted the increasing complexity of the field toward "compound" tasks. **Zhang et al. (2023)**, in **"A Survey on Aspect-Based Sentiment Analysis: Tasks, Methods, and Challenges,"** provide a comprehensive taxonomy of these compound tasks, including Aspect Sentiment Triplet Extraction (ASTE) and Aspect Sentiment Quad Prediction (ASQP). They critique current research for its reliance on expensive, high-resource language data and suggest that the shift toward pre-trained language models (PLMs) has fundamentally changed the solution perspective, though cross-lingual reliability remains an open challenge.

Finally, **Hua et al. (2024)**, in their paper **"A Systematic Review of Aspect-Based Sentiment Analysis: Domains, Methods, and Trends,"** conducted a Systematic Literature Review (SLR) screening 519 primary studies using an innovative automatic filtering process based on PDF-mining. Their review identifies a systemic lack of dataset and domain diversity in existing research and warns of "domain mismatch" issues where models trained on one industry (e.g., Laptops) fail to generalize to another (e.g., Hotels). Their work emphasizes the importance of multi-domain benchmarks—a core component of the M-ABSA dataset utilized in this project—to ensure the development of practical, real-world ABSA applications.

## 3. Methodology
### 3.1 Dataset Exploration and Statistics
This project utilizes the **M-ABSA (2025) dataset (Wu et al., 2025)**. This dataset is unique as it covers 7 domains (Food, Restaurant, Coursera, Laptop, Sight, Phone, Hotel) and provides parallel annotations for 21 languages.

**Descriptive Statistics:**
- **Total Samples:** 438,342 (Merged)
- **Training Set:** 248,425 samples (56.7%)
- **Validation Set:** 63,362 samples (14.5%)
- **Testing Set:** 126,555 samples (28.8%)
- **Most Frequent Aspects:** "Food," "Service," "Course," "Staff," "Price."

**Challenge Analysis:**
A primary challenge in this dataset is the high imbalance of sentiment labels. Approximately 70% of the reviews are positive, which can lead to model bias. Furthermore, the multilingual nature of the data poses significant tokenization hurdles for traditional TF-IDF models, as character-level features vary wildly between languages like Chinese (logographic) and Arabic (right-to-left script).

> **[INSERT FIG 1 HERE: sentiment_distribution.png - Comprehensive sentiment breakdown across the full corpus]**

> **[INSERT FIG 2 HERE: top_aspects.png - Visualization of the 15 most frequent aspect terms]**

### 3.2 Model Implementation
The baseline model for this draft focuses on a traditional statistical approach:
1.  **Vectorization:** TF-IDF (Term Frequency-Inverse Document Frequency). We utilized a sublinear TF scaling to minimize the impact of repetitive multilingual tokens. Unigrams and bigrams were included with a maximum feature limit of 20,000.
2.  **Input Fusion:** A "Sentence-Aspect Pair" approach. Each input was formatted as `"{Sentence} [ASPECT] {Aspect Term}"`. This ensures that for a multi-aspect sentence, the model correctly focuses on the context surrounding the specific aspect being rated.
3.  **Classification:** Logistic Regression was selected for its efficiency on large datasets. We used **'balanced' class weights** to ensure the model did not ignore the minority "negative" and "neutral" classes.

## 4. Preliminary Results and Analysis
The model was evaluated on the complete 126,555-sample test set across all 21 languages and 7 domains.

| Metric | Result |
| :--- | :--- |
| Accuracy | 67.3% |
| Precision (Weighted) | 75.0% |
| Recall (Weighted) | 67.3% |
| F1-Score (Weighted) | 70.0% |

**Analysis of Results:**
The preliminary findings show that while the weighted F1-score is a respectable 70.0%, the macro-average reflects significant performance gaps between classes. The model achieves an F1-score of **0.79 on positive** sentiments but only **0.35 on neutral** sentiments. This confirms the project's hypothesis: a more advanced contextual model (like DeBERTa-v3) is likely required for a scientifically robust understanding of granular sentiment, particularly where linguistic cues are subtle.

## 5. Conclusion and Future Work
This draft successfully establishes a foundational benchmark for 21-language ABSA. The project demonstrates that while traditional models like Logistic Regression are efficient at handling "Big Data" (400k+ samples), they lack the semantic depth required for high-accuracy multi-element extraction across diverse languages.

**Future Work for Final Submission:**
1.  **State-of-the-Art Transformer Architecture:** We plan to implement and fine-tune **DeBERTa-v3**. This model's unique handling of relative position and attention is expected to bridge the 0.35 vs 0.79 F1-score gap observed in our baseline.
2.  **Comparative Model Evaluation:** In addition to DeBERTa-v3, we will test the performance of **other various transformer models** to compare their semantic robustness and computational efficiency within our multilingual framework.
3.  **Domain Adaptation Analysis:** Evaluating performance variability across the 7 diverse domains to identify if the model is hindered by domain-specific linguistic shifts.

## 6. References
1. Pontiki, M., et al. (2014). **SemEval-2014 Task 4: Aspect Based Sentiment Analysis**. [https://aclanthology.org/S14-2004/](https://aclanthology.org/S14-2004/)
2. Zhang, W., et al. (2023). **A Survey on Aspect-Based Sentiment Analysis: Tasks, Methods, and Challenges**. *IEEE Transactions on Knowledge and Data Engineering*. [https://arxiv.org/abs/2203.01054](https://arxiv.org/abs/2203.01054)
3. Sun, C., et al. (2019). **Utilizing BERT for Aspect-Based Sentiment Analysis via Constructing Auxiliary Sentence**. *NAACL-HLT*. [https://arxiv.org/abs/1903.09588](https://arxiv.org/abs/1903.09588)
4. Hua, Y., et al. (2024). **A Systematic Review of Aspect-Based Sentiment Analysis: Domains, Methods, and Trends**. *Artificial Intelligence Review*. [https://link.springer.com/article/10.1007/s10462-024-10906-z](https://link.springer.com/article/10.1007/s10462-024-10906-z)
5. Wu, Y., et al. (2025). **M-ABSA: A Multilingual Dataset for Aspect-Based Sentiment Analysis**. *EMNLP 2025*. [https://huggingface.co/datasets/Multilingual-NLP/M-ABSA](https://huggingface.co/datasets/Multilingual-NLP/M-ABSA)
