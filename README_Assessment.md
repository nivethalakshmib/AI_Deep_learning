# Week 3 Assessment: Deep Learning & NLP

**Project:** Customer Feedback Classification  
**Scope:** Neural networks, PyTorch training, classical NLP, word embeddings, transformers, and FastAPI serving  
**Assessment format:** Individual, hands-on (approximately 6 hours)

> **Results disclaimer:** This README is based on the Week 3 assessment brief. The PDF provides requirements and *illustrative expected outputs*, not verified execution logs. Values marked **Example from assessment** are not claimed as achieved. Replace `Not recorded` fields with outputs from your own runs before submitting.

## Project overview

The project explores classification of customer feedback by sentiment or category through four tasks:

1. **Neural Network Fundamentals:** Implement and train a NumPy XOR network and verify gradients.
2. **PyTorch Training Pipeline:** Build, train, validate, save, and reload an MLP classifier.
3. **Classical NLP Baseline and Embeddings:** Compare TF-IDF classification with averaged word embeddings.
4. **Transformers and Model Serving:** Explore DistilBERT, fine-tune a classifier, compare baselines, and serve predictions through FastAPI.

## Technologies

Python, NumPy, Matplotlib, PyTorch, scikit-learn, pandas, Gensim or pretrained GloVe, Hugging Face Transformers and Datasets, FastAPI, and Uvicorn. Install only the dependencies your actual implementation uses.

---

## Task 1: Neural Network Fundamentals

### Setup and implementation

- XOR input `X = [[0,0], [0,1], [1,0], [1,1]]`; labels `y = [0,1,1,0]`.
- NumPy network architecture: **2-4-1**, hidden **ReLU**, output **Sigmoid**.
- Training: **5,000 epochs**, gradient descent, binary cross-entropy, learning rate **0.5**.
- Implement `relu`, `sigmoid`, `softmax`, `mse`, and `cross_entropy`.
- Test softmax using `[2.0, 1.0, 0.1]`.
- Compare loss curves at learning rates **0.01**, **0.5**, and **5** to inspect slow learning and possible instability or divergence. Actual behavior can depend on initialization and implementation.

### Output record

| Output | Example from assessment | Your observed output |
|---|---|---|
| `softmax([2.0, 1.0, 0.1])` | `[0.659, 0.242, 0.099]` (rounded) | Not recorded |
| Gradient `w.grad` | `-32.0` | Not recorded |
| Gradient `b.grad` | `-16.0` | Not recorded |
| XOR predictions, in input order | `[0.02, 0.97, 0.97, 0.03]` | Not recorded |
| Loss curve | Plot requested | Not attached |
| Learning-rate comparison | `0.01`, `0.5`, `5` | Not recorded |

### Gradient check

For `L = (w*x + b - t)^2` with `w=1`, `x=2`, `b=0`, `t=10`:

- Prediction: `1*2 + 0 = 2`; residual: `2 - 10 = -8`.
- `dL/dw = 2(wx+b-t)x = 2(-8)(2) = -32`.
- `dL/db = 2(wx+b-t) = 2(-8) = -16`.

These analytical values should match PyTorch autograd.

### Regularization concepts

- **Dropout:** Randomly disables some units during training to reduce co-adaptation. It is disabled at inference.
- **Batch Normalization:** Normalizes intermediate activations using batch statistics during training. It can stabilize gradient flow and accelerate optimization.
- **Early Stopping:** Monitors validation performance and ends training when improvement stalls. It can limit overfitting and retain the best-performing checkpoint.

---

## Task 2: PyTorch Training Pipeline

### Setup and implementation

- Dataset: **Breast cancer dataset**, or trainer-provided alternative; scale features using training data statistics only.
- Custom `CsvDataset(Dataset)` with `__len__` and `__getitem__`.
- Training and validation `DataLoader`s; **batch size 32**, training `shuffle=True`.
- `MLP(nn.Module)` containing **Linear**, **ReLU**, **Dropout**, and **BatchNorm1d** layers; report trainable parameter count.
- Training loop: `zero_grad -> forward -> loss -> backward -> step` with **Adam**, up to **40 epochs**.
- Track training loss and validation accuracy; apply early stopping.
- Save `state_dict`, instantiate a new model, reload weights, switch to `eval()` mode, and verify validation accuracy is unchanged.
- Compare against a scikit-learn **LogisticRegression** baseline on the same split.

### Output record

| Metric | Example from assessment | Your observed output |
|---|---|---|
| Parameters | `4,000` | Not recorded |
| Best validation accuracy | `0.97` | Not recorded |
| Best epoch | `28` | Not recorded |
| Reloaded-model accuracy | `0.97` (identical) | Not recorded |
| Logistic regression accuracy | No example provided | Not recorded |
| Early stopping epoch | No example provided | Not recorded |

**Validation note:** Record the exact model architecture, split, random seed, scaling procedure, and saved checkpoint to make the reported results reproducible.

---

## Task 3: Classical NLP Baseline and Embeddings

### Setup and implementation

- Use a labeled dataset with **at least 300 short texts** for customer-feedback sentiment or ticket category.
- Preprocess text with lowercase conversion, punctuation handling, and tokenization.
- Train a `TfidfVectorizer` + `LogisticRegression` pipeline.
- Report **accuracy**, **macro F1**, and the **confusion matrix** on held-out data.
- Show the **10 most important words per class** based on model coefficients.
- Load pretrained **`glove-wiki-gigaword-50`** vectors or train **Word2Vec**.
- For **two chosen words**, report their **five nearest neighbors** each, and try `king - man + woman`.
- Average word embeddings into sentence vectors; train and evaluate an embedding-based classifier using the same split as TF-IDF.

### Output record

| Metric | Example from assessment | Your observed output |
|---|---|---|
| Dataset size | Minimum `300` texts | Not recorded |
| TF-IDF test accuracy | `0.84` | Not recorded |
| TF-IDF macro F1 | `0.83` | Not recorded |
| Confusion matrix | Required | Not recorded |
| Top 10 words per class | Required | Not recorded |
| Nearest neighbors | 5 for each of 2 words | Not recorded |
| Analogy `king - man + woman` | `queen` | Not recorded |
| Averaged embedding test accuracy | Required for comparison | Not recorded |

**Interpretation:** TF-IDF captures discriminative word weighting, while averaged embeddings can capture some semantic similarity but lose word order. Report measured results rather than assuming one always wins.

---

## Task 4: Transformers, Fine-Tuning, and Serving

### Tokenizer and pretrained pipelines

- Use a **DistilBERT tokenizer** on **two example sentences**; report **tokens**, **input IDs**, and **attention masks**.
- Run pretrained **`sentiment-analysis`** and **`ner`** pipelines on **three sentences each**; capture their predictions.
- Fine-tune **`distilbert-base-uncased`** on the labeled dataset (a subset is permitted) using Hugging Face **Trainer** for **2-3 epochs**. Colab/GPU can be used if available.
- Report fine-tuned **accuracy** and **F1** based on an evaluation split.

### Tokenizer and pipeline output record

| Evidence | Your observed output |
|---|---|
| Tokenizer sentence 1: tokens, IDs, mask | Not recorded |
| Tokenizer sentence 2: tokens, IDs, mask | Not recorded |
| Sentiment pipeline, 3 sentences | Not recorded |
| NER pipeline, 3 sentences | Not recorded |
| Fine-tuning epochs (2-3) | Not recorded |
| Fine-tuned accuracy and F1 | Not recorded |

### TF-IDF vs DistilBERT comparison

Use the **same held-out evaluation data** and document your timing conditions.

| Model | Accuracy | Macro F1 | Training time | Inference time |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | Not recorded | Not recorded | Not recorded | Not recorded |
| Fine-tuned DistilBERT | Not recorded | Not recorded | Not recorded | Not recorded |

### FastAPI serving

- Implement **`POST /predict`**.
- Load the saved tokenizer and trained model **once on application startup**, not on every request.
- For valid nonempty text, return a **label** and **confidence**.
- Reject empty text with **HTTP 422**; validate both empty strings and whitespace-only input.
- Include a screenshot of a successful API response in the repository or submission.

Example request shape (adjust the field name to match your actual API):

```json
{"text": "The support team was helpful."}
```

Example response shape **for documentation only, not a measured prediction**:

```json
{"label": "positive", "confidence": 0.95}
```

The confidence above is illustrative, not produced by a model run.

### BERT vs GPT: Five-point comparison

1. **BERT** uses an encoder architecture to create contextual representations of input text.
2. **GPT** uses a decoder architecture and predicts text autoregressively.
3. Bidirectional encoder context makes BERT-style models convenient for sequence classification.
4. Decoder-only GPT models are commonly used for free-form generation and can also perform classification.
5. **Choice:** Fine-tuned DistilBERT is a practical fit for this customer-feedback classification assessment, subject to measured performance and deployment constraints.

---

## Evidence checklist before uploading to GitHub

- [ ] Task 1 execution results and loss-curve image, including learning-rate experiments.
- [ ] Task 1 softmax output, XOR predictions, and autograd gradient evidence.
- [ ] Task 2 training log, parameter count, best validation epoch, reload verification, and logistic regression comparison.
- [ ] Task 3 dataset description, TF-IDF classification metrics, confusion matrix, top words, embedding neighbors/analogy, and sentence-embedding comparison.
- [ ] Task 4 tokenizer outputs, both pretrained-pipeline outputs, fine-tuning evaluation, and completed model-comparison table.
- [ ] FastAPI `POST /predict` successful response screenshot and HTTP `422` validation evidence.
- [ ] Update all **Not recorded** fields and replace illustrative outputs with actual values.
- [ ] Remove secrets, access keys, passwords, private data, and `.env` before committing.

## Reproducibility

To make the submission reproducible, add the actual source notebooks/scripts, dataset access instructions (without private data), dependency versions or a `requirements.txt`, and your model checkpoint or approved download instructions. State any specific run commands your repository supports; none are asserted here because the supplied assessment contains no implementation files.