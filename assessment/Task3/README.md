# Task 3: Classical NLP Baseline and Word Embeddings

A customer-feedback sentiment classification exercise in `Task3.py` comparing **TF-IDF + Logistic Regression** with **averaged word embeddings + Logistic Regression** across **positive**, **negative**, and **neutral** labels.

> **Important:** The dataset is **synthetically generated from repeated templates**, not real customer feedback. The TF-IDF results below were reproduced from the attached Python code; the embedding stage was not executed, so embedding metrics and neighbors are not invented.

## Project contents

- `Task3.py`: synthetic dataset creation, text cleaning, TF-IDF classification, feature importance, pretrained GloVe/Word2Vec selection, analogy tests, and embedding-based classification.
- The script generates its text dataset in memory; it does **not** save a CSV or model file.

## Requirements and execution

Python 3 with NumPy, pandas, scikit-learn, and Gensim. The GloVe download also requires internet access. Gensim uses SciPy as a dependency.

```bash
python -m pip install numpy pandas scikit-learn gensim scipy
python Task3.py
```

If GloVe cannot be downloaded, the script attempts to train a small, local Word2Vec model instead. A Gensim import or compatibility error may prevent both paths from running; check dependency versions if this occurs.

## Dataset

The code combines **10 positive**, **10 negative**, and **10 neutral** sentence templates in **12 iterations** (adding `ref0`, `ref4`, or `ref8` in three iterations).

| Property | Value |
|---|---|
| Total rows | 360 |
| Positive | 120 |
| Negative | 120 |
| Neutral | 120 |
| Unique cleaned texts | 120 |
| Training examples | 288 (80%) |
| Test examples | 72 (20%) |
| Split | Stratified, `random_state=42` |

**Data limitation:** Many sentences repeat across the random train/test split. The resulting test performance therefore measures recognition of these synthetic templates, **not generalization to unseen real customer feedback**. For a stronger evaluation, split by template group or use an independent text dataset.

## Text preprocessing

The function `clean_text()` performs:

1. Lowercasing.
2. Replacing non-alphanumeric characters with spaces.
3. Whitespace-based tokenization and rejoining.

## TF-IDF classifier

| Component | Configuration |
|---|---|
| Text features | `TfidfVectorizer(ngram_range=(1, 2), max_features=3000)` |
| Features actually learned | 405 |
| Classifier | `LogisticRegression(max_iter=1000, random_state=42)` |
| Evaluation | Accuracy, macro F1, confusion matrix |

### Reproduced output

The TF-IDF portion was executed using the same functions and model settings as `Task3.py`:

```text
TF-IDF baseline: accuracy 1.00, macro F1 1.00
Classes: ['negative', 'neutral', 'positive']
Confusion Matrix:
 [[24  0  0]
  [ 0 24  0]
  [ 0  0 24]]
```

| Metric | Reproduced result |
|---|---:|
| Accuracy | 1.00 (100%) |
| Macro F1 | 1.00 |
| Correct test predictions | 72 of 72 |

Class-specific top **10 TF-IDF features**, ranked by each logistic-regression coefficient:

- **Negative:** `after`, `subscription`, `renewal`, `warning`, `subscription renewal`, `without`, `failed without`, `renewal failed`, `without warning`, `failed`
- **Neutral:** `at`, `monthly`, `match the`, `features`, `features match`, `product description`, `the product`, `description`, `standard features`, `standard`
- **Positive:** `and`, `is`, `easy setup`, `reliable performance`, `super easy`, `super`, `reliable`, `setup and`, `setup`, `easy`

These ranked features reflect the synthetic vocabulary; common words can remain because the vectorizer does not remove stop words.

## Word embeddings

`load_embeddings()` first attempts **`glove-wiki-gigaword-50`** (50-dimensional pretrained GloVe) through `gensim.downloader`.

If unavailable, the code tries a local **Word2Vec** fallback with:

- `vector_size=50`, `window=3`, `min_count=1`
- Skip-gram `sg=1`, `epochs=300`, `seed=42`
- A small, five-sentence toy corpus

The script then:

- Prints the **five nearest neighbors** of `support` and `refund`, when present in the vocabulary.
- Computes the closest match to **`king - man + woman`** when all terms are available.
- Represents each customer feedback sentence by the **mean of its available word vectors** (or a zero vector when none are found).
- Fits another logistic regression classifier to these vectors and evaluates **accuracy** and **macro F1** on the same train/test split.

### Embedding output status

| Output | Status |
|---|---|
| Actual embedding source used | Not verified |
| Five nearest words to `support` | Not recorded |
| Five nearest words to `refund` | Not recorded |
| `king - man + woman` result | Not recorded; `queen` is not guaranteed, especially for the tiny fallback corpus |
| Averaged embedding accuracy | Not recorded |
| Averaged embedding macro F1 | Not recorded |

## Model comparison

| Model | Accuracy | Macro F1 | Measurement status |
|---|---:|---:|---|
| TF-IDF + Logistic Regression | **1.00** | **1.00** | Reproduced from code |
| Average embeddings + Logistic Regression | Not recorded | Not recorded | Run full embedding stage |

**Interpretation:** TF-IDF performs perfectly on the repeated synthetic templates, but the score should not be presented as evidence of real-world sentiment-classification accuracy. Embedding results depend on whether pretrained GloVe or the minimal fallback Word2Vec vectors are used.

## GitHub submission checklist

- [ ] Include `Task3.py`.
- [ ] Record whether GloVe or fallback Word2Vec was actually used.
- [ ] Add the nearest-neighbor lists and word-analogy output from your run.
- [ ] Fill in the embedding accuracy and macro F1 results.
- [ ] Discuss duplicate-template leakage and limitations of the synthetic dataset.
- [ ] Optionally add an independent dataset evaluation before claiming generalization.
- [ ] Do not upload passwords, tokens, `.env` files, or proprietary customer text.

## Reproducibility note

The TF-IDF metrics and top features were reproduced by executing the dataset generation, preprocessing, and scikit-learn portions of the supplied file. The entire script was **not** run through Gensim in this environment, and no embedding result is asserted without evidence.
