# Week 3 - Day 3 | Deep Learning & NLP

A practical introduction to **PyTorch data pipelines and model persistence**, followed by **text preprocessing, TF-IDF classification, and word embeddings**.

> **Note:** This README documents the assignment requirements and expected checks from the training sheets. Actual model accuracy, similarity scores, and training outputs must be added from your own notebook runs; they are not supplied in the assignment.

## Topics covered

- Custom `Dataset`, `DataLoader`, batching, shuffling, `random_split`, and `num_workers`
- Training an MLP with PyTorch, saving/loading `state_dict`, and single-row inference
- Text cleaning, tokenization, TF-IDF, cosine similarity, and text classification
- GloVe / Word2Vec embeddings, nearest neighbors, vector analogies, and sentence similarity

## Tech stack

Python, PyTorch, pandas, NumPy, scikit-learn, gensim, Jupyter Notebook; Matplotlib is useful for the optional PCA visualization.

## Part 1: Deep Learning with PyTorch

### Task 1: Custom Dataset and DataLoader

- Implement `CsvDataset(Dataset)` with `__init__`, `__len__`, and `__getitem__` to read a CSV and return `(features, label)` tensors.
- Create a `DataLoader(batch_size=32, shuffle=True)` and inspect one feature batch.
- Split the dataset into training and validation sets using `random_split`.
- Compare `num_workers=0` and `num_workers=2`: this parameter sets the number of subprocesses used for loading data; `0` means loading in the main process.
- Iterate over one epoch and count the batches.

**Expected full-dataset check from the assignment:**

```text
Dataset size: 569
Batch features: torch.Size([32, 30])
Number of batches: 18
```

The check above applies to the full dataset with batch size 32; splitting it into train and validation sets changes the batch counts for each split.

### Task 2: Train, Save, and Reload an MLP

1. Train a multilayer perceptron (MLP) using the DataLoaders for **30 epochs**.
2. Evaluate and report validation accuracy.
3. Save model weights with `torch.save(model.state_dict(), 'model.pt')`.
4. Instantiate the same model architecture, restore weights with `load_state_dict`, and call `eval()`.
5. Re-evaluate the restored model on the same validation data and verify its accuracy matches the pre-save result.
6. Implement `predict(features)` to return a predicted label and probability for one new row.

**Why `state_dict`?** It saves learned parameters without serializing an entire Python model object, making the weight file more flexible to maintain and restore when the architecture is defined in code.

**Results to record after running:**

| Check | Actual result |
| --- | --- |
| Validation accuracy before saving | Add notebook result |
| Validation accuracy after loading | Add notebook result |
| Same accuracy confirmed | Add Yes/No after checking |
| Sample predicted label and probability | Add notebook result |

**Submission evidence:** Include code and a screenshot showing identical accuracy before saving and after reloading.

**Bonus:** Save a checkpoint including model state, optimizer state, and epoch, then resume training.

## Part 2: Natural Language Processing

### Task 1: Text Preprocessing and TF-IDF

**Input support tickets:**

1. I was charged twice for my subscription
2. The app crashes when I open settings
3. Please reset my password, cannot log in
4. Refund not received for cancelled order
5. Error 500 when uploading a file
6. How do I change my registered email

**Workflow:**

1. Convert text to lowercase, remove punctuation, and tokenize.
2. Use `TfidfVectorizer` to create a TF-IDF feature matrix.
3. Print the feature matrix shape and the five highest-scoring words in ticket 1.
4. Use TF-IDF cosine similarity to find the closest ticket to **"cannot log in to my account"**.
5. Build a separate labeled collection of **30 support tickets**, train a `LogisticRegression` classifier, and print test accuracy.

**What TF-IDF measures:**

- **Term frequency (TF)** reflects how strongly a word occurs in a document.
- **Inverse document frequency (IDF)** reduces the emphasis on words common across documents.
- Their combination highlights terms that are more distinctive to a given document within the collection.

**Results to record after running:**

| Check | Actual result |
| --- | --- |
| TF-IDF matrix shape | Add notebook result |
| Top five terms in ticket 1 | Add notebook result |
| Most similar ticket and similarity score | Add notebook result |
| Logistic Regression accuracy | Add notebook result |

**Submission evidence:** Include the code and the calculated similarity result.

### Task 2: Word Embeddings

- Load pretrained **GloVe 50-dimensional vectors** using `gensim.downloader` with `glove-wiki-gigaword-50`, or train Word2Vec on your own corpus.
- Display the **five nearest words** for `king` and `computer`.
- Test the analogy `king - man + woman` using `most_similar`.
- Average the word vectors in each sentence to construct sentence embeddings and compare two sentences using cosine similarity.

**Expected analogy result:** `king - man + woman -> queen` (top result in the assignment's example; actual ranking depends on the embeddings used).

**Why embeddings capture meaning better than TF-IDF:**

1. Embeddings position words in a continuous numerical space.
2. Words used in similar contexts can have similar vectors even when they are different words.
3. This lets embeddings represent semantic relationships that exact-term TF-IDF features generally miss.
4. Vector operations support meaning-based similarity comparisons and analogies.

**Results to record after running:**

| Check | Actual result |
| --- | --- |
| Nearest five words to `king` | Add notebook result |
| Nearest five words to `computer` | Add notebook result |
| Analogy top prediction | Add notebook result |
| Sentence-pair cosine similarity | Add notebook result |

**Bonus:** Project **30 word vectors** into two dimensions with PCA and plot the result.

## How to run

1. Install the packages needed by your notebook, for example:

   ```bash
   pip install torch pandas numpy scikit-learn gensim jupyter matplotlib
   ```

2. Open the submitted notebook in Jupyter and run its cells in order.
3. Ensure the CSV dataset is at the path referenced in your notebook, and download pretrained embeddings if you choose the GloVe option.
4. Review the printed metrics and output tables; replace the **Add notebook result** entries in this README with verified values.
5. Add your code, `README.md`, and relevant output screenshot(s) to the GitHub repository. Only commit `model.pt` if the assignment or repository requirements call for submitting the weights.

## Submission checklist

- [ ] Custom CSV Dataset, DataLoader, split, worker comparison, and batch count
- [ ] MLP trained for 30 epochs with validation accuracy reported
- [ ] Model weights saved, reloaded, and accuracy verified with a screenshot
- [ ] Single-row prediction with label and probability
- [ ] Preprocessing, TF-IDF matrix, keyword scores, and similarity result
- [ ] 30-ticket logistic regression classification and accuracy
- [ ] Word embedding nearest neighbors, analogy, and sentence similarity
- [ ] Optional checkpoint-resume and PCA bonus tasks, if attempted

---
