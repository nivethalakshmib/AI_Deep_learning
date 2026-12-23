# Task 4: Transformers, Fine-Tuning, and FastAPI Serving

This project uses `Task4.py` to explore **DistilBERT tokenization**, pretrained **sentiment** and **NER** pipelines, **three-class customer-feedback classification**, comparison with a **TF-IDF + Logistic Regression** baseline, and a **FastAPI `POST /predict`** endpoint.

> **Result status:** The TF-IDF baseline below was reproduced from the attached source. DistilBERT fine-tuning, pretrained pipeline predictions, training/inference timings, and API responses have **not been verified by an end-to-end run**. Do not report illustrative API responses as measured results.

## Project files and generated artifacts

| Item | Purpose |
|---|---|
| `Task4.py` | Training pipeline, evaluation, and FastAPI application |
| `distilbert_checkpoints/` | Hugging Face Trainer epoch checkpoints, generated during training |
| `distilbert_feedback_model/` | Saved fine-tuned model and tokenizer, generated after training |
| API response screenshot | Required assessment evidence, add after testing the API |

## Requirements

Python 3, NumPy, pandas, PyTorch, scikit-learn, Hugging Face `datasets` and `transformers`, `accelerate`, FastAPI, Uvicorn, and Pydantic v2. Model downloads require internet access on the first run; a GPU/Colab environment is recommended for fine-tuning.

```bash
python -m pip install numpy pandas torch scikit-learn datasets transformers accelerate fastapi uvicorn "pydantic>=2"
```

Some Transformers releases have different `Trainer` and `TrainingArguments` keyword support. Use a compatible release if you encounter `eval_strategy` or `processing_class` errors.

## Running the project

**1. Train the classifier and view pipeline outputs:**

```bash
python Task4.py
```

The `main()` function tokenizes samples, runs model pipelines, constructs the synthetic dataset, evaluates TF-IDF, fine-tunes DistilBERT, prints the comparison table, and saves the model.

**2. Start the API after the saved model directory exists:**

```bash
uvicorn Task4:app --host 127.0.0.1 --port 8000
```

**3. Open interactive API documentation:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

The server loads the saved tokenizer and model once at startup. Set the `MODEL_DIR` environment variable if your model is saved outside `./distilbert_feedback_model`.

## Task A: DistilBERT tokenizer and pretrained pipelines

Base tokenizer: **`distilbert-base-uncased`**.

Two tokenizer demonstration sentences:

1. `The billing team resolved my refund in two hours.`
2. `The app freezes whenever I export CSV reports.`

For each, the script prints the **tokens**, **input IDs**, and **attention mask** after padding/truncation.

Sentiment pipeline demonstration sentences:

1. `Customer support was super helpful and fast.`
2. `My order arrived damaged and late.`
3. `The invoice was sent to my email.`

NER pipeline demonstration sentences:

1. `Sundar Pichai met with teams at Google in Mountain View.`
2. `Acme Corp shipped the order from Berlin to Chennai.`
3. `Priya contacted Microsoft support on Tuesday.`

**Execution caveat:** The sentiment pipeline is configured with `model="distilbert-base-uncased"`, which is a **base pretrained encoder**, not a sentiment-fine-tuned classifier. Thus any sentiment labels produced are not reliable sentiment evidence. The NER pipeline uses an unspecified default model, which can vary by installed package/version. Record actual outputs and model versions after running.

| Pipeline output | Status |
|---|---|
| Token IDs and masks for 2 sentences | Not captured |
| Sentiment predictions for 3 sentences | Not captured |
| NER entities for 3 sentences | Not captured |

## Task B: Customer-feedback dataset

The code creates **300 synthetic feedback rows** from **10 templates per class**, repeated in **10 iterations**. Some iterations append `[ref0]` or `[ref5]`.

| Property | Value |
|---|---|
| Classes | `0 = negative`, `1 = neutral`, `2 = positive` |
| Balance | 100 rows per class |
| Distinct cleaned texts | 90 |
| Training examples | 240 |
| Validation examples | 60 |
| Split | Stratified 80/20, `random_state=42` |
| Preprocessing for TF-IDF | Lowercasing, punctuation removal, whitespace normalization |

**Major limitation:** Repeated templates occur across the random training/validation split. Validation accuracy on this dataset is likely inflated and does not establish generalization to genuinely new customer feedback.

## Task C: TF-IDF baseline output

- Features: `TfidfVectorizer(ngram_range=(1, 2), max_features=3000)`
- Trained TF-IDF vocabulary: **376 features**
- Classifier: `LogisticRegression(max_iter=1000, random_state=42)`

The preprocessing, train/test split, and scikit-learn classifier from the attached source were reproduced with these outputs:

```text
TF-IDF accuracy: 1.0000
TF-IDF macro F1: 1.0000
Confusion matrix (labels 0, 1, 2):
[[20, 0, 0],
 [0, 20, 0],
 [0, 0, 20]]
```

These **100% validation results are on the repeated synthetic templates**, not an independent real-world benchmark.

## Task D: DistilBERT fine-tuning configuration

| Parameter | Implementation |
|---|---|
| Base checkpoint | `distilbert-base-uncased` |
| Classification head | 3 labels |
| Framework | Hugging Face Trainer |
| Training epochs | 3 |
| Train batch size | 16 per device |
| Validation batch size | 32 per device |
| Learning rate | `3e-5` |
| Max token length | 128 |
| Evaluation / checkpoint strategy | Every epoch |
| Best checkpoint | Loaded at end of training |
| Logging steps | 10 |
| Seed | 42 |
| Metrics | Accuracy and macro F1 |
| Training output directory | `./distilbert_checkpoints` |
| Final saved directory | `./distilbert_feedback_model` |

## Task E: Model comparison

The code uses `time.perf_counter()` and prints training and inference timing in seconds. The TF-IDF time covers vectorizer fitting and logistic model fitting; transformer evaluation time is measured with `trainer.evaluate`, so the timing methods are **not directly equivalent** as currently implemented.

| Model | Accuracy | Macro F1 | Training time (s) | Inference/evaluation time (s) |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | **1.0000** (reproduced) | **1.0000** (reproduced) | Not recorded | Not recorded |
| Fine-tuned DistilBERT | Not recorded | Not recorded | Not recorded | Not recorded |

Fill the remaining values using the script's `=== Model Comparison Table ===` output after a successful run. For a fair inference-speed comparison, benchmark both against the same number of examples under controlled conditions.

## Task F: FastAPI prediction endpoint

**Endpoint:** `POST /predict`  
**Request:** JSON object with one nonblank string field, `text`.  
**Successful response:** `label` and `confidence`. The score is the softmax probability of the selected class, rounded to four decimals.

Example request:

```json
{"text": "The support team resolved my issue quickly."}
```

**Response shape only (fictional values, not an executed prediction):**

```json
{"label": "positive", "confidence": 0.95}
```

Blank or whitespace-only text is rejected by a Pydantic `field_validator` with **HTTP 422**; a missing `text` field also fails request validation.

API test command:

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d '{"text":"The support team resolved my issue quickly."}'
```

Take a **screenshot of a real successful API response** for submission. The API will not start unless the saved model files are present and loadable.

## BERT vs GPT: Five key points

1. **BERT** is an encoder-style Transformer that builds context-rich representations from text.
2. **GPT** is a decoder-style Transformer typically trained for autoregressive next-token prediction.
3. Encoder models support compact classification heads for labeling an entire input.
4. Decoder models are strong for text generation and can be prompted or adapted for classification.
5. **Choice for this assessment:** DistilBERT is a suitable compact encoder model for sentiment classes, pending measured evaluation on independent data.

## GitHub submission checklist

- [ ] Upload `Task4.py` and this `README.md`.
- [ ] Record the two tokenization outputs, three sentiment results, and three NER results.
- [ ] Paste the full measured TF-IDF vs DistilBERT comparison table with timings.
- [ ] Confirm the fine-tuned model was saved and the API loads it successfully.
- [ ] Include a successful `/predict` response screenshot and verify the 422 response for blank text.
- [ ] Mention the synthetic dataset, duplicate-template leakage, and pretrained pipeline limitations.
- [ ] Exclude `.env`, passwords, tokens, private data, and unnecessarily large model caches.

## Verification status

Only the scikit-learn TF-IDF section was independently recomputed from `Task4.py`; no Hugging Face checkpoint was downloaded, no transformer training was completed, and no FastAPI endpoint was tested in this session. Final transformer or API metrics should be filled in using measured execution output.
