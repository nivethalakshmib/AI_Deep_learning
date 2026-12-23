import re
import time
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)


def build_feedback_dataset() -> pd.DataFrame:
    """Balanced 300-row customer feedback dataset (3 classes: 0=negative, 1=neutral, 2=positive)."""
    pos = [
        "love the fast delivery and great support",
        "amazing product quality works smoothly every day",
        "very happy with the customer service team",
        "super easy setup and reliable performance",
        "excellent value for money highly recommended",
        "billing issue resolved quickly and politely",
        "clean interface and helpful onboarding guide",
        "best purchase this year exceeded expectations",
        "friendly agent fixed my account in minutes",
        "battery life is fantastic and charging is quick",
    ]
    neu = [
        "order arrived on schedule as listed",
        "standard features match the product description",
        "updated my address in profile settings",
        "received invoice pdf via email today",
        "package left at front door at noon",
        "requested export of monthly usage logs",
        "changed plan from monthly to annual",
        "average performance nothing special to note",
        "tracking shows item cleared customs hub",
        "submitted ticket asking about warranty terms",
    ]
    neg = [
        "terrible support took days to reply",
        "app crashes every time i export reports",
        "charged twice on my invoice very frustrating",
        "broken packaging and missing cables in box",
        "slow response times and unhelpful chat bot",
        "subscription renewal failed without warning",
        "poor build quality stopped working after week",
        "refund still pending after two weeks wait",
        "confusing checkout flow lost my cart items",
        "worst experience would not buy again",
    ]

    rows = []
    for i in range(10):
        tag = f" [ref{i}]" if i % 5 == 0 else ""
        for t in neg:
            rows.append((f"{t}{tag}", 0))
        for t in neu:
            rows.append((f"{t}{tag}", 1))
        for t in pos:
            rows.append((f"{t}{tag}", 2))
    return pd.DataFrame(rows, columns=["text", "label"])


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def main():
    model_name = "distilbert-base-uncased"
    device = 0 if torch.cuda.is_available() else -1

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    sample_two = [
        "The billing team resolved my refund in two hours.",
        "The app freezes whenever I export CSV reports.",
    ]
    enc = tokenizer(sample_two, padding=True, truncation=True, return_tensors="pt")
    print("=== DistilBERT Tokenizer Output (2 sentences) ===")
    for i, s in enumerate(sample_two):
        print(f"Sentence {i+1}: {s}")
        print(" tokens: ", tokenizer.convert_ids_to_tokens(enc["input_ids"][i]))
        print(" input_ids: ", enc["input_ids"][i].tolist())
        print(" attention_mask:", enc["attention_mask"][i].tolist())

    sentiment_sentences = [
        "Customer support was super helpful and fast.",
        "My order arrived damaged and late.",
        "The invoice was sent to my email.",
    ]
    ner_sentences = [
        "Sundar Pichai met with teams at Google in Mountain View.",
        "Acme Corp shipped the order from Berlin to Chennai.",
        "Priya contacted Microsoft support on Tuesday.",
    ]
    sent_pipe = pipeline("sentiment-analysis", model=model_name, device=device)
    ner_pipe = pipeline("ner", aggregation_strategy="simple", device=device)

    print("\n=== Sentiment Pipeline (3 sentences) ===")
    for s, out in zip(sentiment_sentences, sent_pipe(sentiment_sentences)):
        print(f" {s} -> {out}")

    print("\n=== NER Pipeline (3 sentences) ===")
    for s, out in zip(ner_sentences, ner_pipe(ner_sentences)):
        entities = [(e["entity_group"], e["word"], round(float(e["score"]), 3)) for e in out]
        print(f" {s} -> {entities}")

    df = build_feedback_dataset()
    df["clean_text"] = df["text"].apply(clean_text)

    train_df, val_df = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=42
    )

    t0 = time.perf_counter()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    X_tr = vec.fit_transform(train_df["clean_text"])
    X_va = vec.transform(val_df["clean_text"])
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr, train_df["label"])
    tfidf_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    tfidf_preds = clf.predict(X_va)
    tfidf_inf_time = time.perf_counter() - t0

    tfidf_acc = accuracy_score(val_df["label"], tfidf_preds)
    tfidf_f1 = f1_score(val_df["label"], tfidf_preds, average="macro")

    label2id = {"negative": 0, "neutral": 1, "positive": 2}
    id2label = {0: "negative", 1: "neutral", 2: "positive"}

    tr_ds = Dataset.from_pandas(train_df[["text", "label"]].reset_index(drop=True))
    va_ds = Dataset.from_pandas(val_df[["text", "label"]].reset_index(drop=True))

    def tokenize_batch(batch):
        return tokenizer(batch["text"], truncation=True, padding=True, max_length=128)

    tr_ds = tr_ds.map(tokenize_batch, batched=True)
    va_ds = va_ds.map(tokenize_batch, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label=id2label,
        label2id=label2id,
    )

    save_dir = "./distilbert_feedback_model"
    args = TrainingArguments(
        output_dir="./distilbert_checkpoints",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=3e-5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=10,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tr_ds,
        eval_dataset=va_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    t0 = time.perf_counter()
    trainer.train()
    bert_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    eval_out = trainer.evaluate(va_ds)
    bert_inf_time = time.perf_counter() - t0

    bert_acc = float(eval_out["eval_accuracy"])
    bert_f1 = float(eval_out["eval_macro_f1"])

    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)

    comparison = pd.DataFrame(
        [
            {
                "Model": "TF-IDF + LogisticRegression",
                "Accuracy": round(tfidf_acc, 4),
                "Macro F1": round(tfidf_f1, 4),
                "Training Time (s)": round(tfidf_train_time, 3),
                "Inference Time (s)": round(tfidf_inf_time, 4),
            },
            {
                "Model": "DistilBERT (fine-tuned)",
                "Accuracy": round(bert_acc, 4),
                "Macro F1": round(bert_f1, 4),
                "Training Time (s)": round(bert_train_time, 3),
                "Inference Time (s)": round(bert_inf_time, 4),
            },
        ]
    )
    print("\n=== Model Comparison Table ===")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
import os
from contextlib import asynccontextmanager
import torch
from fastapi import FastAPI
from pydantic import BaseModel, field_validator
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = os.getenv("MODEL_DIR", "./distilbert_feedback_model")
state = {}


class PredictRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("text must not be empty")
        return v.strip()


class PredictResponse(BaseModel):
    label: str
    confidence: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    model.eval()
    state["device"] = device
    state["tokenizer"] = tokenizer
    state["model"] = model
    yield
    state.clear()


app = FastAPI(title="Feedback Classifier API", lifespan=lifespan)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    tokenizer = state["tokenizer"]
    model = state["model"]
    device = state["device"]

    inputs = tokenizer(
        req.text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())

    id2label = model.config.id2label
    label = id2label.get(pred_idx, id2label.get(str(pred_idx), str(pred_idx)))
    return PredictResponse(label=label, confidence=round(confidence, 4))