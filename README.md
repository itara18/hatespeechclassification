# Multi-Level Hate Word and Intent Classification in Nepali Language

A multi-task NLP system that simultaneously classifies Nepali social media
comments across four dimensions: hate detection, category, severity, and intent.

---

## What this does

Most hate speech systems just tell you if something is hate or not. This one
goes further. For each comment it tells you:

- **Is it hate?** (binary)
- **What category?** — general abuse, sexualized slur, identity attack, threat, political
- **How severe?** — mild, moderate, severe
- **What's the intent?** — insult, offensive, aggressive

---

## Live Demo

Type any Nepali comment and get real time predictions with confidence scores
and hate word highlights.

**Hate speech detected:**

![Demo hate 1](screenshots/demo_hate1.png)

![Demo hate 2](screenshots/demo_hate2.png)

**Not hate speech:**

![Demo not hate](screenshots/demo_not_hate.png)

> Demo and model weights available on request.

---

## Pipeline

![Pipeline](screenshots/pipeline.png)

Raw Nepali social media comments → atomic sentence splitting → manual
annotation → preprocessing → tokenization → multi-task classification

---

## Dataset

- 10,041 unique Nepali social media comments
- Collected from Facebook, TikTok, YouTube and Reddit
- Manually annotated by the project team across all four dimensions
- No publicly available multi-label Nepali hate speech dataset existed —
  we built it from scratch

### Dataset Distribution

![EDA Distribution](screenshots/eda_distribution.png)

- General abuse is the largest hate category (~4,000 instances)
- Mild severity is the most common severity level
- Insult is the most common intent (55.2%), followed by offensive (27.9%)
  and aggressive (16.9%)
- Dataset has natural class imbalance typical of real world hate speech data

---

## Models Compared

We ran 9 systematic experiments comparing classical ML against transformers.
We didn't just go with transformers from the start.

**Classical ML (7 experiments):**
- Word2Vec + TF-IDF + SVM with GridSearchCV
- Word2Vec + TF-IDF + SVM with custom search
- Word2Vec + TF-IDF + SVM hierarchical
- Word2Vec + SMOTE + separate SVMs
- FastText + TF-IDF + SVM
- FastText + TF-IDF + XGBoost
- FastText + TF-IDF + MultiOutput SVM

**Transformers (2 experiments):**
- XLM-RoBERTa (fine-tuned, xlm-roberta-base)
- MuRIL (fine-tuned, multilingual representations for Indian languages)

---

## Results

| Model | is_hate F1 | category F1 | severity F1 | intent F1 |
|---|---|---|---|---|
| W2V + TF-IDF + SVM (GridSearchCV) | 0.8381 | 0.6128 | 0.5289 | 0.5448 |
| W2V + TF-IDF + SVM (CustomCV) | 0.8365 | 0.6128 | 0.5248 | 0.5434 |
| W2V + TF-IDF + SVM Hierarchical | 0.8371 | 0.6116 | 0.5266 | 0.5416 |
| W2V + SMOTE + Separate SVMs | 0.8317 | 0.5885 | 0.5022 | 0.5469 |
| FT + TF-IDF + MultiOutput SVM | 0.8213 | 0.5437 | 0.5069 | 0.5216 |
| FT + TF-IDF + XGBoost | 0.7945 | 0.4765 | 0.4593 | 0.4761 |
| FT + TF-IDF + SVM | 0.8213 | 0.5446 | 0.5099 | 0.5225 |
| MuRIL | 0.9099 | 0.5869 | 0.5928 | 0.5355 |
| **XLM-RoBERTa (best)** | **0.9267** | **0.7095** | **0.6483** | **0.5876** |

**XLM-RoBERTa detailed results:**

| Task | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| is_hate | 0.8955 | 0.8818 | 0.9765 | 0.9267 |
| category | 0.7277 | 0.7168 | 0.7277 | 0.7095 |
| severity | 0.6560 | 0.6528 | 0.6560 | 0.6483 |
| intent | 0.6376 | 0.6396 | 0.6376 | 0.5876 |

---

## Confusion Matrices

### Binary Hate Detection
![Confusion Matrix is_hate](screenshots/cm_ishate.png)

Out of 2,009 test samples — 538 true negatives, 1,246 true positives.
Only 114 hate comments missed (high recall) and 111 false alarms.

### Hate Category Classification
![Confusion Matrix category](screenshots/cm_category.png)

General abuse and identity attack show strongest diagonal dominance.
Threat and sexualized slur are harder to distinguish due to smaller
sample sizes.

### Severity Classification
![Confusion Matrix severity](screenshots/cm_severity.png)

Main confusion is between mild and moderate — the boundary between
them is genuinely ambiguous even for human annotators.

### Intent Classification
![Confusion Matrix intent](screenshots/cm_intent.png)

Hardest task across all models. Offensive and insult are frequently
confused — they overlap heavily in real Nepali social media language.

---

## Evaluation Curves

### ROC Curve — Binary Hate Detection (AUC = 0.947)
![ROC Curve](screenshots/roc_curve.png)

### Precision-Recall Curves — All Tasks
![PR Curves](screenshots/pr_curves.png)

Binary hate detection (AP = 0.966) is highly reliable. Multi-class
tasks show more variation across classes as expected.

---

## Key Findings

**Transformers beat classical ML on every single task** — improvements
ranged from 7 to 10 percentage points depending on the task.

**Classical models hit a ceiling.** All Word2Vec+SVM experiments plateaued
around 0.84 F1 for hate detection regardless of tuning strategy. The
bottleneck was the feature representation, not the classifier.

**Intent was the hardest task across all models.** Inferring why someone
said something is harder than identifying what they said — it needs
pragmatic understanding that even transformers only partially capture.

**SMOTE didn't help.** It improved precision slightly but dropped recall,
resulting in a net negative F1. Synthetic samples for complex multi-class
hate labels introduce noise rather than useful signal.

**FastText underperformed Word2Vec** despite its subword advantage —
likely because the corpus was too small for it to learn quality Nepali
subword representations.

**XLM-RoBERTa vs MuRIL on category.** Both strong on binary detection
(0.9267 vs 0.9099) but XLM-RoBERTa's category F1 (0.710) substantially
beat MuRIL's (0.587). XLM-RoBERTa's 100-language pre-training likely
exposed it to more diverse hate vocabulary.

---

## Methodology Summary

- **Data collection:** Public comments from Facebook, TikTok, YouTube, Reddit
- **Annotation:** Manual annotation by the team across all four dimensions
- **Preprocessing:** Whitespace normalization, duplicate removal,
  Nepali stopword removal (280 stopwords)
- **Feature extraction:** TF-IDF, Word2Vec, FastText for classical;
  XLMRobertaTokenizer (max 128 tokens) for transformers
- **Training split:** 80/20 stratified on is_hate (~8,032 train / ~2,009 test)
- **Transformer training:** 3 epochs, AdamW optimizer,
  learning rate 2×10⁻⁵, batch size 16, GPU accelerated
- **Multi-task heads:** Four separate linear classification heads on top
  of shared XLM-RoBERTa backbone

---

## Tech Stack

- Python, PyTorch, HuggingFace Transformers
- XLM-RoBERTa, MuRIL
- Scikit-learn, Word2Vec, FastText, TF-IDF
- Streamlit (demo interface)
- Google Colab (training)

---

## Team

Final year project — BE Information Technology
Everest Engineering College, Pokhara University (2026)

| Arati Khatri | 
| Nabina Thapa | 
| Shristi Sintan |
| Sunita Nepali | 

Supervised by Er. Mukunda Paudel,
Head of Department of Computer Engineering