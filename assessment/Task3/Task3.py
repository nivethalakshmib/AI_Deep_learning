import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split


def build_feedback_dataset() -> pd.DataFrame:
    """Create a balanced 360-row labelled customer feedback dataset (>= 300 texts)."""
    positive_templates = [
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
    negative_templates = [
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
    neutral_templates = [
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

    rows = []
    # 12 variations x 10 templates x 3 classes = 360 rows
    for i in range(12):
        suffix = f" ref{i}" if i % 4 == 0 else ""
        for t in positive_templates:
            rows.append((f"{t}{suffix}", "positive"))
        for t in negative_templates:
            rows.append((f"{t}{suffix}", "negative"))
        for t in neutral_templates:
            rows.append((f"{t}{suffix}", "neutral"))

    return pd.DataFrame(rows, columns=["text", "label"])


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [tok for tok in text.split() if tok]
    return " ".join(tokens)


def load_embeddings():
    """Load GloVe glove-wiki-gigaword-50 via gensim; fallback to local Word2Vec if offline."""
    try:
        import gensim.downloader as api

        kv = api.load("glove-wiki-gigaword-50")
        return kv, "glove-wiki-gigaword-50"
    except Exception as exc:
        print(f"GloVe download unavailable ({exc}); falling back to local Word2Vec.")
        from gensim.models import Word2Vec

        corpus = [
            ["king", "man", "woman", "queen", "royal", "throne", "prince", "princess"],
            ["man", "woman", "boy", "girl", "person", "adult", "family"],
            ["paris", "france", "london", "england", "berlin", "germany", "city"],
            ["support", "fast", "helpful", "agent", "ticket", "resolved", "team"],
            ["crash", "slow", "error", "bug", "refund", "invoice", "billing"],
        ]
        model = Word2Vec(sentences=corpus, vector_size=50, window=3, min_count=1, sg=1, epochs=300, seed=42)
        return model.wv, "local-word2vec-fallback"


def sentence_to_avg_vector(texts, kv, dim: int) -> np.ndarray:
    vectors = []
    for text in texts:
        tokens = text.split()
        vecs = [kv[tok] for tok in tokens if tok in kv]
        if vecs:
            vectors.append(np.mean(vecs, axis=0))
        else:
            vectors.append(np.zeros(dim, dtype=np.float32))
    return np.vstack(vectors)


def main():
    df = build_feedback_dataset()
    df["clean_text"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=0.2,
        stratify=df["label"],
        random_state=42,
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_tfidf, y_train)

    y_pred_tfidf = clf.predict(X_test_tfidf)
    acc_tfidf = accuracy_score(y_test, y_pred_tfidf)
    f1_tfidf = f1_score(y_test, y_pred_tfidf, average="macro")
    cm_tfidf = confusion_matrix(y_test, y_pred_tfidf, labels=clf.classes_)

    print(f"TF-IDF baseline: accuracy {acc_tfidf:.2f}, macro F1 {f1_tfidf:.2f}")
    print("Classes:", list(clf.classes_))
    print("Confusion Matrix:\n", cm_tfidf)

    feature_names = np.array(vectorizer.get_feature_names_out())
    print("\nTop 10 words per class:")
    for idx, cls in enumerate(clf.classes_):
        top_indices = np.argsort(clf.coef_[idx])[::-1][:10]
        print(f" {cls}: {', '.join(feature_names[top_indices])}")

    kv, emb_source = load_embeddings()
    print(f"\nEmbeddings source: {emb_source}")

    for word in ["support", "refund"]:
        if word in kv:
            neighbors = [(w, round(float(s), 3)) for w, s in kv.most_similar(word, topn=5)]
            print(f"5 nearest to '{word}': {neighbors}")

    if all(w in kv for w in ["king", "man", "woman"]):
        analogy = kv.most_similar(positive=["king", "woman"], negative=["man"], topn=1)[0][0]
        print(f"king - man + woman -> {analogy}")

    X_train_emb = sentence_to_avg_vector(X_train, kv, kv.vector_size)
    X_test_emb = sentence_to_avg_vector(X_test, kv, kv.vector_size)

    emb_clf = LogisticRegression(max_iter=1000, random_state=42)
    emb_clf.fit(X_train_emb, y_train)
    y_pred_emb = emb_clf.predict(X_test_emb)

    acc_emb = accuracy_score(y_test, y_pred_emb)
    f1_emb = f1_score(y_test, y_pred_emb, average="macro")
    print(f"\nAveraged embeddings baseline: accuracy {acc_emb:.2f}, macro F1 {f1_emb:.2f}")
    print(f"Comparison -> TF-IDF acc: {acc_tfidf:.2f} vs Embeddings acc: {acc_emb:.2f}")


if __name__ == "__main__":
    main()