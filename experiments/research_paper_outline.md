# =============================================================================
# Research Paper Outline - Intent-Based Academic Chatbot
# IEEE Conference Paper Format
# =============================================================================

## Title
**Intent-Based Academic Chatbot Using Multi-Pipeline NLP Classification: A Comparative Study of TF-IDF and BERT Representations**

## Authors
[Author Names], Department of Computer Science, [University Name]

---

## I. Abstract

This paper presents a production-grade intent-based academic chatbot system
that classifies student queries into predefined academic and administrative
intents using three distinct NLP pipelines. We compare TF-IDF with Logistic
Regression, TF-IDF with Linear SVM, and BERT sentence embeddings with
Logistic Regression across a custom-curated dataset of 10 academic intents
with over 1,000 training examples. Our experiments evaluate classification
accuracy, calibration quality, inference latency, and model size. Results
demonstrate that [pipeline X] achieves the best F1-macro score of [X.XX],
while [pipeline Y] offers the optimal latency-accuracy trade-off for
production deployment. The system includes confidence-based unknown intent
handling, temperature-scaled calibration, and a REST API suitable for
university-scale deployment.

---

## II. Introduction

- Motivation: Growing need for automated student support systems
- Problem: Manual handling of repetitive academic queries is resource-intensive
- Contribution: End-to-end ML system with multi-pipeline comparison
- Scope: 10 academic/administrative intents covering common university queries

---

## III. Related Work

- Rule-based chatbots (AIML, pattern matching)
- Retrieval-based approaches
- Intent classification with traditional ML (Naive Bayes, SVM)
- Transformer-based intent classification (BERT, DistilBERT)
- Academic chatbot implementations in literature
- Comparison with commercial solutions (Dialogflow, Rasa)

---

## IV. Methodology

### A. Mathematical Formulation

**Intent Classification as Multi-Class Classification:**

Given a query $x \in \mathcal{X}$ (text space), predict intent $y \in \{1, 2, ..., K\}$
where $K = 10$ is the number of intent classes.

**Feature Extraction:**

For TF-IDF: $\phi_{tfidf}(x) = [w_1, w_2, ..., w_V]$ where $w_i = tf(t_i, x) \cdot \log\frac{N}{df(t_i)}$

For BERT: $\phi_{bert}(x) = f_{BERT}(x) \in \mathbb{R}^{384}$ (for all-MiniLM-L6-v2)

### B. Loss Functions

**Logistic Regression (Cross-Entropy Loss):**

$$\mathcal{L}(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} y_{ik} \log P(y_k | x_i; \theta)$$

where $P(y_k | x_i; \theta) = \frac{\exp(\theta_k^T \phi(x_i))}{\sum_{j=1}^{K} \exp(\theta_j^T \phi(x_i))}$

**Linear SVM (Hinge Loss):**

$$\mathcal{L}(\theta) = \frac{1}{2}||\theta||^2 + C \sum_{i=1}^{N} \max(0, 1 - y_i \cdot \theta^T \phi(x_i))$$

### C. Optimization

- Logistic Regression: L-BFGS (quasi-Newton method), convergence in O(n·K·d) per iteration
- Linear SVM: Coordinate descent, dual formulation
- Regularization: L2 penalty with C=1.0

### D. Calibration

**Temperature Scaling:**

$$P_{calibrated}(y_k | x) = \frac{\exp(z_k / T)}{\sum_{j=1}^{K} \exp(z_j / T)}$$

where $T$ is the temperature parameter optimized via NLL minimization.

**Expected Calibration Error (ECE):**

$$ECE = \sum_{b=1}^{B} \frac{n_b}{N} |acc(b) - conf(b)|$$

---

## V. System Architecture

- Modular pipeline design with interchangeable components
- Preprocessing pipeline with configurable steps
- Confidence-based unknown intent handling
- REST API with rate limiting and monitoring
- Model versioning and registry

---

## VI. Dataset

- 10 intent classes: greeting, course_info, admission, fee_structure,
  scholarship, exam_schedule, library, hostel, placement, farewell
- 100+ examples per intent (1,000+ total)
- Diversity: short/long queries, slang, typos, paraphrases, mixed-case
- 80/20 stratified train/test split
- Data augmentation: synonym replacement, random insertion

---

## VII. Experiments

### A. Experimental Setup
- 5-fold cross-validation on training set
- Stratified 80/20 train/test split
- Metrics: Accuracy, Precision (macro), Recall (macro), F1 (macro), ECE

### B. Results (Placeholder)

| Pipeline | Accuracy | F1 (Macro) | ECE | Training Time | Latency |
|----------|----------|-----------|-----|--------------|---------|
| TF-IDF + LR | 0.XX | 0.XX | 0.XX | X.Xs | X.Xms |
| TF-IDF + SVM | 0.XX | 0.XX | 0.XX | X.Xs | X.Xms |
| BERT + LR | 0.XX | 0.XX | 0.XX | X.Xs | X.Xms |

### C. Confusion Matrix Analysis
- Identification of most confused intent pairs
- Error analysis on high-confidence misclassifications

### D. Calibration Analysis
- Reliability diagrams for each pipeline
- ECE comparison before and after temperature scaling

---

## VIII. Complexity Analysis

| Pipeline | Training Complexity | Inference Complexity | Space Complexity |
|----------|-------------------|---------------------|-----------------|
| TF-IDF + LR | O(n·V + n·V·K·i) | O(V + V·K) | O(V + V·K) |
| TF-IDF + SVM | O(n·V + n·V·K·i) | O(V + V·K) | O(V + V·K) |
| BERT + LR | O(n·L·d² + n·d·K·i) | O(L·d² + d·K) | O(L·d² + d·K) |

Where: n=samples, V=vocabulary, K=classes, i=iterations, L=layers, d=hidden dim

---

## IX. Bias-Variance Analysis

- TF-IDF models: Higher bias (bag-of-words assumption), lower variance
- BERT model: Lower bias (semantic understanding), potentially higher variance
- Regularization (C parameter) controls bias-variance trade-off
- Cross-validation standard deviation as variance proxy

---

## X. Scalability Discussion

- TF-IDF pipelines scale linearly with vocabulary and dataset size
- BERT inference is compute-bound (GPU recommended for >1000 req/s)
- Prediction caching reduces redundant computation
- Horizontal scaling via load balancer with stateless API

---

## XI. Limitations

1. Fixed intent taxonomy (requires retraining for new intents)
2. No multi-intent detection (single-label classification)
3. No contextual dialog management (stateless per-query)
4. BERT model size may be prohibitive for edge deployment
5. Dataset is synthetically curated (not from real student interactions)
6. English-only (no multilingual support)

---

## XII. Future Work

1. Multi-intent detection with multi-label classification
2. Few-shot learning for new intent adaptation
3. Contextual dialog with conversation state management
4. Multilingual support using multilingual BERT
5. Active learning pipeline for continuous model improvement
6. Knowledge graph integration for structured academic data
7. Retrieval-Augmented Generation (RAG) for open-ended queries
8. Deployment study with real university student population

---

## XIII. Conclusion

Summarize key findings, best pipeline recommendation, deployment
considerations, and contributions to the field.

---

## References

[1] Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers," NAACL 2019.
[2] Reimers & Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," EMNLP 2019.
[3] Guo et al., "On Calibration of Modern Neural Networks," ICML 2017.
[4] Zhang et al., "Character-level Convolutional Networks for Text Classification," NeurIPS 2015.
[5] Rasa Open Source Documentation, https://rasa.com/docs/
