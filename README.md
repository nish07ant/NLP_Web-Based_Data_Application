# NLP Web-Based Data Application

Predict whether a **clothing review** recommends the product (label `Recommended` ∈ {0,1}) using **Natural Language Processing** and **Machine Learning**.

This repository contains the **preprocessing pipeline**, **feature representations** (Bag-of-Words, embeddings, TF‑IDF‑weighted embeddings), and **classification experiments** with 5‑fold cross‑validation.

> Course: RMIT – COSC2820/2815 Advanced Programming for Data Science  
> Milestone I: Natural Language Processing

---

## Repository Structure

```
.
├── clean.ipynb                # Notebook: Task 2 & 3 (feature generation + modelling)
├── data.csv                   # (RMIT-modified) reviews dataset
├── processed.csv              # Preprocessed outputs (auditable cleaning trace)
├── vocab.txt                  # Alphabetically sorted vocab: word:idx (idx starts at 0)
├── count_vectors.txt          # Sparse BoW counts per review (#doc, idx:freq,...)
├── q1_summary.csv             # Results: model × feature representation (5-fold CV)
├── q2_summary.csv             # Results: Title vs Review vs Both (5-fold CV)
├── stopwords_en.txt           # Provided stopwords used during preprocessing
└── README.md                  # You are here
```


## Problem

Given free‑text **Review Text** (and optionally **Title**), predict whether the customer **recommends** the item.

**Task 1 – Preprocessing**
- Regex tokenization: `r"[a-zA-Z]+(?:[-'][a-zA-Z]+)?"`
- Lowercasing; remove tokens with length < 2
- Stopword removal using `stopwords_en.txt`
- Prune tokens with **TF=1** (corpus singletons)
- Drop **top‑20** by **document frequency** (ubiquitous words)
- Build deterministic **vocabulary** (alphabetical, 0‑indexed) → `vocab.txt`
- Save auditable cleaned data → `processed.csv`

**Task 2 – Feature Representations**
1) **Bag‑of‑Words (Counts)** using `vocab.txt` → exported to `count_vectors.txt` (sparse format)  
2) **Unweighted Embeddings** (average of pretrained word vectors)  
3) **TF‑IDF‑Weighted Embeddings** (weighted average of word vectors)

**Task 3 – Classification & Evaluation**
- Models (examples): Logistic Regression, Linear SVM, Naive Bayes / Random Forest
- **5‑fold stratified cross‑validation**, report Accuracy + F1
- **Q1:** Which feature representation performs best?  
- **Q2:** Does **Title** add signal? Compare **Title**, **Review**, **Both**

---

## Reproducibility (Quickstart)

> **Python ≥ 3.9** recommended.

```bash
# 1) Create environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 2) Install core libraries
pip install numpy pandas scikit-learn matplotlib gensim

# 3) (Optional) If you use GloVe/Word2Vec/FastText, place vectors in ./embeddings and point the notebook to them
# embeddings/glove.6B.100d.txt  (example)

# 4) Run notebooks in order
#   - Task 1 (if in a separate notebook): produce processed.csv and vocab.txt
#   - Task 2 & 3 (clean.ipynb): generate count_vectors.txt; train/evaluate models (Q1, Q2)
```

**Determinism tips**
- Fix random seeds in Python/NumPy/sklearn
- Fit TF‑IDF **inside each CV fold** only (avoid data leakage)

---

## Results (summaries)

### Q1 – Language Model Comparison
The table below summarises model performance across **Bag‑of‑Words**, **Unweighted Embeddings**, and **TF‑IDF‑Weighted Embeddings**.

| Feature               | Model              |   Accuracy_mean |   Accuracy_std |   F1_mean |      F1_std |
|:----------------------|:-------------------|----------------:|---------------:|----------:|------------:|
| BagOfWords_counts     | LinearSVC          |        0.858305 |     0.00205723 |  0.914167 | 0.00113329  |
| BagOfWords_counts     | LogisticRegression |        0.876157 |     0.00223584 |  0.926188 | 0.00131458  |
| BagOfWords_counts     | RandomForest       |        0.860238 |     0.00246153 |  0.919505 | 0.00126498  |
| Embeddings_tfidf      | LinearSVC          |        0.837809 |     0.0033218  |  0.908007 | 0.00180924  |
| Embeddings_tfidf      | LogisticRegression |        0.838012 |     0.00262119 |  0.907265 | 0.00144325  |
| Embeddings_tfidf      | RandomForest       |        0.822958 |     0.00156826 |  0.901891 | 0.000828779 |
| Embeddings_unweighted | LinearSVC          |        0.839436 |     0.00277811 |  0.908584 | 0.00164221  |
| Embeddings_unweighted | LogisticRegression |        0.841013 |     0.0038608  |  0.908658 | 0.002318    |
| Embeddings_unweighted | RandomForest       |        0.822856 |     0.00207706 |  0.901685 | 0.0011105   |

### Q2 – Does More Information Help? (Title vs Review vs Both)
The table below compares using **Title only**, **Review only**, or **Both**.

| Representation   | Scope   | Model              |   Accuracy_mean |   Accuracy_std |   F1_mean |      F1_std |
|:-----------------|:--------|:-------------------|----------------:|---------------:|----------:|------------:|
| Counts           | both    | LinearSVC          |        0.870969 |     0.00164493 |  0.921686 | 0.000900148 |
| Counts           | both    | LogisticRegression |        0.890347 |     0.00137616 |  0.934364 | 0.000826575 |
| Counts           | both    | RandomForest       |        0.874631 |     0.00253008 |  0.927087 | 0.0013804   |
| Counts           | desc    | LinearSVC          |        0.858305 |     0.00205723 |  0.914167 | 0.00113329  |
| Counts           | desc    | LogisticRegression |        0.876157 |     0.00223584 |  0.926188 | 0.00131458  |
| Counts           | desc    | RandomForest       |        0.860238 |     0.00246153 |  0.919505 | 0.00126498  |
| Counts           | title   | LinearSVC          |        0.865019 |     0.00345084 |  0.920467 | 0.002043    |
| Counts           | title   | LogisticRegression |        0.865781 |     0.00469491 |  0.922242 | 0.00258694  |
| Counts           | title   | RandomForest       |        0.860391 |     0.00282924 |  0.916934 | 0.00178643  |
| Emb_tfidf        | both    | LinearSVC          |        0.850269 |     0.00220448 |  0.913952 | 0.00131768  |
| Emb_tfidf        | both    | LogisticRegression |        0.848032 |     0.00312722 |  0.912024 | 0.00183708  |
| Emb_tfidf        | both    | RandomForest       |        0.828705 |     0.00189643 |  0.904584 | 0.000972766 |
| Emb_tfidf        | desc    | LinearSVC          |        0.837809 |     0.0033218  |  0.908007 | 0.00180924  |
| Emb_tfidf        | desc    | LogisticRegression |        0.838012 |     0.00262119 |  0.907265 | 0.00144325  |
| Emb_tfidf        | desc    | RandomForest       |        0.822958 |     0.00156826 |  0.901891 | 0.000828779 |
| Emb_tfidf        | title   | LinearSVC          |        0.847523 |     0.0040536  |  0.912451 | 0.00235048  |
| Emb_tfidf        | title   | LogisticRegression |        0.84732  |     0.00418284 |  0.911829 | 0.00244706  |
| Emb_tfidf        | title   | RandomForest       |        0.854796 |     0.00480858 |  0.915924 | 0.00275744  |
| Emb_unweighted   | both    | LinearSVC          |        0.854135 |     0.00307384 |  0.915814 | 0.00182874  |
| Emb_unweighted   | both    | LogisticRegression |        0.854287 |     0.00356723 |  0.915303 | 0.00211547  |

> Full results in `q1_summary.csv` and `q2_summary.csv`.

---

## File Format Notes

- **`vocab.txt`** – `word:idx`, sorted **alphabetically**, indices start at **0**.  
- **`count_vectors.txt`** – one line per document:  
  ```
  #<doc_index>,<word_idx>:<freq>,<word_idx>:<freq>,...
  ```
- **`processed.csv`** – auditable trace: cleaned tokens per review (+ label).

---

## Design Choices & Rationale

- Remove TF=1 singletons → reduces dimensionality/noise from typos/one‑offs.  
- Drop top‑20 by DF → ubiquitous domain words add little discriminative power.  
- TF‑IDF‑weighted embeddings → combine **semantics** (embeddings) with **importance** (TF‑IDF).  
- Robust column detection & defensive fallbacks (e.g., missing Title) keep the pipeline portable.

---

## Data
- Dataset: RMIT‑modified version of *Women’s E‑Commerce Clothing Reviews*.

---

## Acknowledgements

- Scikit‑learn, pandas, NumPy  
- Pretrained embeddings: GloVe / Word2Vec / FastText (as used)  
- Course: RMIT COSC2820/2815 – Advanced Programming for Data Science

---
