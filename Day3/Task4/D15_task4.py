import re
import numpy as np
import gensim.downloader as api
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

kv = api.load("glove-wiki-gigaword-50")

for word in ("king", "computer"):
    neighbors = kv.most_similar(word, topn=5)
    print(f"5 nearest words to '{word}': {[(w, round(s, 4)) for w, s in neighbors]}")

analogy_res = kv.most_similar(positive=["king", "woman"], negative=["man"], topn=5)
print(
    f"\nAnalogy (king - man + woman) -> {analogy_res[0][0]} (top result): "
    f"{[(w, round(s, 4)) for w, s in analogy_res]}"
)


def sentence_vector(sentence: str, model=kv) -> np.ndarray:
    tokens = re.findall(r"[a-z]+", sentence.lower())
    vecs = [model[t] for t in tokens if t in model]
    if not vecs:
        return np.zeros(model.vector_size, dtype=np.float32)
    return np.mean(vecs, axis=0)


s1 = "I cannot log in to my account"
s2 = "User is unable to sign in with password"
v1 = sentence_vector(s1)
v2 = sentence_vector(s2)
sim = cosine_similarity(v1.reshape(1, -1), v2.reshape(1, -1))[0, 0]
print(f"\nSentence 1: {s1}")
print(f"Sentence 2: {s2}")
print(f"Cosine similarity: {sim:.4f}")

words_30 = [
    "king", "queen", "prince", "princess", "man", "woman", "boy", "girl",
    "computer", "laptop", "software", "hardware", "server", "network", "data", "code",
    "doctor", "nurse", "hospital", "patient", "medicine", "clinic",
    "car", "bus", "train", "bike", "road", "driver", "city", "country",
]
matrix_30 = np.vstack([kv[w] for w in words_30])
coords_2d = PCA(n_components=2, random_state=42).fit_transform(matrix_30)

plt.figure(figsize=(10, 7))
plt.scatter(coords_2d[:, 0], coords_2d[:, 1])
for word, (x, y) in zip(words_30, coords_2d):
    plt.annotate(word, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=9)
plt.title("30 GloVe Word Vectors Projected to 2D with PCA")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("glove_pca_30_words.png", dpi=150)

print("Saved PCA plot to glove_pca_30_words.png")