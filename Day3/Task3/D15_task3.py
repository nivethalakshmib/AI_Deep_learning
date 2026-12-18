import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

tickets = [
    "I was charged twice for my subscription",
    "The app crashes when I open settings",
    "Please reset my password, cannot log in",
    "Refund not received for cancelled order",
    "Error 500 when uploading a file",
    "How do I change my registered email",
]


def preprocess(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


tokens_list = [preprocess(t) for t in tickets]
print("Tokens:")
for i, tok in enumerate(tokens_list, start=1):
    print(f" {i}. {tok}")

# Build TF-IDF features (keep single-character tokens like 'a' with token_pattern=r"(?u)\b\w+\b")
vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
X = vectorizer.fit_transform(tickets)
feature_names = np.array(vectorizer.get_feature_names_out())

print(f"\nTF-IDF shape: {X.shape}")

row_0 = X[0].toarray().ravel()
top5_idx = np.argsort(row_0)[::-1][:5]
top5_words = [(feature_names[i], round(float(row_0[i]), 4)) for i in top5_idx]
print(f"Top 5 words in ticket 1: {top5_words}")

query = "cannot log in to my account"
q_vec = vectorizer.transform([query])
sims = cosine_similarity(q_vec, X).ravel()
best_idx = int(np.argmax(sims))

print("\nSimilarity scores:")
for i, score in enumerate(sims):
    print(f" Ticket {i + 1}: {score:.4f} -> {tickets[i]}")
print(
    f"Most similar to '{query}': Ticket {best_idx + 1} "
    f"(score={sims[best_idx]:.4f}) -> '{tickets[best_idx]}'"
)

labeled_tickets = [
    
    ("I was charged twice for my subscription", "billing"),
    ("Refund not received for cancelled order", "billing"),
    ("Invoice shows wrong tax amount", "billing"),
    ("Credit card declined on renewal", "billing"),
    ("Need a receipt for last month payment", "billing"),
    ("Subscription renewed without warning", "billing"),
    ("Overbilled on annual plan", "billing"),
    ("How to update billing address", "billing"),
    ("Partial refund missing from bank", "billing"),
    ("Promo code did not apply at checkout", "billing"),
    ("Please reset my password, cannot log in", "auth"),
    ("How do I change my registered email", "auth"),
    ("Two factor authentication code not arriving", "auth"),
    ("Account locked after failed sign in", "auth"),
    ("Forgot username for my account", "auth"),
    ("Login page keeps redirecting me", "auth"),
    ("Unable to verify email address", "auth"),
    ("Session expires immediately after login", "auth"),
    ("SSO sign in button not working", "auth"),
    ("Cannot access account from new device", "auth"),
    ("The app crashes when I open settings", "technical"),
    ("Error 500 when uploading a file", "technical"),
    ("Dashboard chart fails to load", "technical"),
    ("Export to CSV times out", "technical"),
    ("Push notifications are delayed", "technical"),
    ("Dark mode breaks text contrast", "technical"),
    ("Search bar returns blank results", "technical"),
    ("Syncing with calendar freezes app", "technical"),
    ("Attachment preview not rendering", "technical"),
    ("Mobile app lags on startup", "technical"),
]

texts = [t for t, _ in labeled_tickets]
labels = [y for _, y in labeled_tickets]

X_train_txt, X_test_txt, y_train, y_test = train_test_split(
    texts, labels, test_size=0.3, random_state=42, stratify=labels
)

clf_vec = TfidfVectorizer(lowercase=True, stop_words="english")
X_train = clf_vec.fit_transform(X_train_txt)
X_test = clf_vec.transform(X_test_txt)

clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nLogisticRegression accuracy (30-ticket set, 9 test): {acc:.4f}")