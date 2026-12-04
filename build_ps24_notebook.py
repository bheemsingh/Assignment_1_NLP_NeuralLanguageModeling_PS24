"""Builds the PS-04 notebook for PS24 (Word Embeddings and Text Classification).

Standard library only. Writes PS-04_PS24_Word_Embeddings.ipynb next to this script.
Part 1 uses pandas, numpy, scikit-learn and matplotlib only, so it can be checked without TensorFlow.
Parts 2 and 3 import TensorFlow/Keras and are meant to run on BITS Prayogshala.
"""
import json
import os
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "PS-04_PS24_Word_Embeddings.ipynb")

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


# ----------------------------------------------------------------- title and team
md(r"""
# PS-04 – Word Embeddings and Text Classification (PS24)

| Team | Member name | BITS ID |
|---|---|---|
| PS-04 | [to be added] | [to be added] |

**Dataset:** `ScienceTopics.csv` (columns `Id`, `Comment`, `Topic`; 3 topics: Biology, Chemistry, Physics).
**Platform:** BITS Prayogshala (Jupyter). Part 1 was also checked locally with pandas and scikit-learn only.

**Approach in one paragraph.** Clean the text, remove duplicates and conflicting labels *before* splitting, and encode words
as integers. Train a feedforward network whose first layer is a 10-dimensional embedding. The embedding is averaged over the
words in each comment (padding is masked) and passed through three 100-unit ReLU layers to a softmax over the three topics.
The learned embedding matrix is then inspected with PCA and cosine similarity.

**Assumptions (stated once, used throughout)**
1. "Embedding layer of shape (,10)" is read as an embedding dimension of **10** per word. The sequence length is fixed by padding.
2. A feedforward network needs one fixed-size vector per comment. The embedding is therefore pooled (average, padding masked). A
   `Flatten` version is compared as an ablation.
3. Labels are integers; loss is sparse categorical cross-entropy; the output layer is softmax with one unit per topic.
4. Duplicates and conflicting labels are removed before splitting, so the test set cannot contain copies of training comments.
5. The validation split is used for all design choices. The test split is used only for the final numbers.
""")

md(r"""
## Part 1 – Data preparation (3 marks)
""")

# ------------------------------------------------------------- imports (no TensorFlow)
code(r'''
import random
import re
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
pd.set_option("display.max_colwidth", 120)
print("numpy", np.__version__, "| pandas", pd.__version__)
''')

# ----------------------------------------------------------------------- 1a load
md(r"""
### 1a. Load the dataset
The file is expected in the same folder as this notebook.
""")

code(r'''
DATA_PATH = "ScienceTopics.csv"
df = pd.read_csv(DATA_PATH)
print("shape:", df.shape)
print("columns:", list(df.columns))
df.head()
''')

# ----------------------------------------------------------------------- 1b EDA
md(r"""
### 1b. Exploratory data analysis
Number of samples, number of categories, and samples per category (bar chart).
""")

code(r'''
n_samples = len(df)
categories = df["Topic"].nunique()
print(f"Number of samples: {n_samples}")
print(f"Number of categories: {categories} -> {sorted(df['Topic'].unique())}")
print("Missing values per column:")
print(df.isna().sum().to_string())

topic_counts = df["Topic"].value_counts()
print("\nSamples per category:")
print(topic_counts.to_string())

fig, ax = plt.subplots(figsize=(6, 4))
topic_counts.plot(kind="bar", ax=ax, color=[plt.cm.tab10(i) for i in range(len(topic_counts))])
ax.set_title("Samples per category")
ax.set_xlabel("Topic")
ax.set_ylabel("Number of comments")
for i, v in enumerate(topic_counts.values):
    ax.text(i, v, str(v), ha="center", va="bottom")
plt.tight_layout()
plt.show()
''')

code(r'''
df["n_words"] = df["Comment"].astype(str).str.split().str.len()
print(df["n_words"].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).round(1).to_string())

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(df["n_words"].clip(upper=400), bins=60, color="#4C72B0")
ax.set_title("Words per comment (clipped at 400 for display)")
ax.set_xlabel("words")
ax.set_ylabel("comments")
plt.tight_layout()
plt.show()

literal_newlines = df["Comment"].astype(str).str.contains(r"\\n", regex=True).sum()
exact_dupes = df.duplicated(["Comment", "Topic"]).sum()
print(f"Comments containing a literal backslash-n sequence: {literal_newlines}")
print(f"Exact duplicate rows (same comment and topic): {exact_dupes}")
''')

md(r"""
**Observations (EDA).** The three topics are imbalanced: Biology has the most comments, Physics the fewest, so accuracy alone can
flatter the model (the majority-class baseline is reported later). Comment length has a long tail: the median is about 14 words
but the longest comments exceed 1,000 words, so the padding length must be chosen from a percentile, not the maximum.
Two quality issues were found: literal `\n` sequences inside the text, and duplicated comments, some of which carry different
topic labels. Both are handled in 1c and 1d.
""")

# ----------------------------------------------------------------------- 1c clean
md(r"""
### 1c. Clean the text
Lowercase; remove punctuation, special characters and numbers. Literal `\n` sequences and real line breaks become spaces first,
so they do not turn into the stray token `n`.
""")

code(r'''
def clean_text(text):
    """Lowercase, turn line breaks into spaces, keep letters only, collapse whitespace."""
    text = str(text)
    text = text.replace("\\n", " ").replace("\n", " ")       # literal backslash-n and real newlines
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)                    # punctuation, special characters, digits
    return re.sub(r"\s+", " ", text).strip()


examples = df["Comment"].head(3).tolist() + [df.loc[df["Comment"].str.contains(r"\\n", regex=True), "Comment"].iloc[0]]
for raw in examples:
    print("RAW  :", str(raw)[:160])
    print("CLEAN:", clean_text(raw)[:160])
    print()
''')

code(r'''
df["clean"] = df["Comment"].map(clean_text)
empty = (df["clean"] == "").sum()
print("comments that are empty after cleaning:", empty)
df_clean = df[df["clean"] != ""].copy()
print("rows after cleaning:", len(df_clean))
''')

# ------------------------------------------------------- 1c (cont.) dedup and conflicts
md(r"""
**Duplicates and conflicting labels (decided before splitting).**
- A comment that appears under *two different topics* gives the model contradictory targets. All copies of such comments are removed.
- Remaining exact duplicates (same cleaned text and topic) are reduced to one copy. Otherwise the same comment could appear in both
  training and test data, and the test score would be inflated.
""")

code(r'''
groups = df_clean.groupby("clean")["Topic"].nunique()
conflicting_texts = groups[groups > 1].index
n_conflict_rows = df_clean["clean"].isin(conflicting_texts).sum()
print("cleaned texts with conflicting topics:", len(conflicting_texts), "| rows affected:", n_conflict_rows)

df_clean = df_clean[~df_clean["clean"].isin(conflicting_texts)]
before = len(df_clean)
df_clean = df_clean.drop_duplicates(subset=["clean", "Topic"], keep="first").reset_index(drop=True)
print("exact duplicates removed:", before - len(df_clean))
print("rows kept for modelling:", len(df_clean))
print(df_clean["Topic"].value_counts().to_string())
''')

# ------------------------------------------------------- 1d/1e split, tokenise, encode
md(r"""
### 1d / 1e. Split, tokenise, encode, and extract features and labels
Stratified split 70 / 15 / 15 (train / validation / test). Words are indexed on the **training split only**. The vocabulary keeps
the most frequent words; any other word maps to an `<OOV>` token. Sequences are padded or truncated to a length taken from the
95th percentile of training-comment lengths.
""")

code(r'''
LABELS = sorted(df_clean["Topic"].unique())
label2id = {lab: i for i, lab in enumerate(LABELS)}
id2label = {i: lab for lab, i in label2id.items()}
df_clean["label"] = df_clean["Topic"].map(label2id)

train_df, temp_df = train_test_split(df_clean, test_size=0.30, stratify=df_clean["label"], random_state=SEED)
val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED)
print("split sizes  train / validation / test:", len(train_df), len(val_df), len(test_df))
print("train class counts:", train_df["Topic"].value_counts().to_dict())
''')

code(r'''
VOCAB_SIZE = 10000          # index 0 is reserved for padding; the most frequent words are kept
EMB_DIM = 10                # embedding dimension required by the assignment
OOV_INDEX = 1               # index of the <OOV> token


class WordIndexer:
    """Word-to-integer mapping built from training text only, equivalent to the Keras defaults:
    index 0 = padding, index 1 = <OOV>, then words by decreasing frequency; words beyond VOCAB_SIZE map to <OOV>."""

    def __init__(self, num_words):
        self.num_words = num_words
        self.word_counts = Counter()
        self.word_index = {}

    def fit_on_texts(self, texts):
        for t in texts:
            self.word_counts.update(t.split())
        self.word_index = {"<OOV>": OOV_INDEX}
        for w, _ in self.word_counts.most_common():
            self.word_index[w] = len(self.word_index) + 1

    def texts_to_sequences(self, texts):
        seqs = []
        for t in texts:
            ids = [self.word_index.get(w, OOV_INDEX) for w in t.split()]
            seqs.append([i if i < self.num_words else OOV_INDEX for i in ids])
        return seqs


def pad_post(seqs, maxlen):
    """Post-padding and post-truncation with 0, as in keras pad_sequences defaults."""
    out = np.zeros((len(seqs), maxlen), dtype="int32")
    for i, s in enumerate(seqs):
        s = s[:maxlen]
        out[i, :len(s)] = s
    return out


tokenizer = WordIndexer(num_words=VOCAB_SIZE)
tokenizer.fit_on_texts(train_df["clean"])          # fitted on training data only

train_seqs = tokenizer.texts_to_sequences(train_df["clean"])
lengths = np.array([len(s) for s in train_seqs])
MAX_LEN = int(np.percentile(lengths, 95))
print("training comment length (tokens): median", np.median(lengths), "| 95th percentile", MAX_LEN, "| max", lengths.max())
print("MAX_LEN used:", MAX_LEN)


def encode(texts):
    return pad_post(tokenizer.texts_to_sequences(texts), MAX_LEN)

X_train, X_val, X_test = encode(train_df["clean"]), encode(val_df["clean"]), encode(test_df["clean"])
y_train, y_val, y_test = train_df["label"].values, val_df["label"].values, test_df["label"].values
print("X_train", X_train.shape, "| X_val", X_val.shape, "| X_test", X_test.shape)
print("vocabulary entries used:", min(len(tokenizer.word_index), VOCAB_SIZE - 1))
''')

md(r"""
**Observations (preparation).** Cleaning shortened and normalised the text. Removing conflicting labels and duplicates changes the
class counts slightly; the counts are printed above so the change is visible. The padding length (95th percentile) keeps almost
all comments whole while avoiding the cost of padding to the longest comment. Splitting before fitting the tokeniser keeps
validation and test words out of the vocabulary; words that appear only in those splits become `<OOV>`.
""")

# ------------------------------------------------------------------ Part 2 model
md(r"""
## Part 2 – Feedforward network with an embedding layer (3 marks)

Architecture: Embedding(10) → average pooling (padding masked) → Dense(100, ReLU) ×3 → Dense(3, softmax).
The ablation replaces the pooling with `Flatten`. Optional dropout is a hyper-parameter (see the search below).
""")

code(r'''
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.keras.utils.set_random_seed(SEED)     # seeds Python, NumPy and TensorFlow together
NUM_CLASSES = len(LABELS)


def build_model(pooling="average", dropout=0.0, learning_rate=1e-3):
    """Embedding -> pooling -> 3 x Dense(100, ReLU) -> softmax over the topics."""
    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32", name="tokens")
    x = layers.Embedding(input_dim=VOCAB_SIZE, output_dim=EMB_DIM, mask_zero=True, name="embedding")(inputs)
    if pooling == "average":
        x = layers.GlobalAveragePooling1D(name="average_pooling")(x)
    else:
        x = layers.Flatten(name="flatten")(x)
    for i in range(3):
        x = layers.Dense(100, activation="relu", name=f"dense_{i + 1}")(x)
        if dropout > 0:
            x = layers.Dropout(dropout, name=f"dropout_{i + 1}")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)
    model = keras.Model(inputs, outputs, name=f"ffnn_{pooling}")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


model_avg = build_model("average", dropout=0.0, learning_rate=1e-3)
model_avg.summary()
''')

md(r"""
### Training with early stopping
Early stopping watches the validation loss and restores the best weights, so the model is not trained past the point where it
starts to overfit.
""")

code(r'''
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
history_avg = model_avg.fit(X_train, y_train, validation_data=(X_val, y_val),
                            epochs=30, batch_size=64, callbacks=[early_stop], verbose=2)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(history_avg.history["loss"], label="train")
axes[0].plot(history_avg.history["val_loss"], label="validation")
axes[0].set_title("Loss")
axes[0].set_xlabel("epoch")
axes[0].legend()
axes[1].plot(history_avg.history["accuracy"], label="train")
axes[1].plot(history_avg.history["val_accuracy"], label="validation")
axes[1].set_title("Accuracy")
axes[1].set_xlabel("epoch")
axes[1].legend()
plt.tight_layout()
plt.show()
''')

md(r"""
**Observations (training).** Read the curves: if validation loss rises while training loss falls, the model overfits; if both
stay high, it underfits. Early stopping shows the epoch that was kept. *(Fill in after running on Prayogshala.)*
""")

# ------------------------------------------- evaluation and model selection on validation
md(r"""
### Hyper-parameter selection (validation split only)
A small grid over learning rate and dropout. Each trial uses early stopping. The best configuration is chosen by **validation**
accuracy. The test split is not used here.
""")

code(r'''
results = []
for lr in [1e-3, 3e-4]:
    for drop in [0.0, 0.3]:
        keras.backend.clear_session()
        tf.random.set_seed(SEED)
        m = build_model("average", dropout=drop, learning_rate=lr)
        h = m.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=30, batch_size=64,
                  callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
                  verbose=0)
        val_loss, val_acc = m.evaluate(X_val, y_val, verbose=0)
        results.append({"learning_rate": lr, "dropout": drop, "epochs_run": len(h.history["loss"]),
                        "val_loss": round(val_loss, 4), "val_accuracy": round(val_acc, 4)})
        print(results[-1])

search_df = pd.DataFrame(results).sort_values("val_accuracy", ascending=False).reset_index(drop=True)
search_df
''')

code(r'''
best = search_df.iloc[0]
print("selected configuration (best validation accuracy):")
print(best.to_string())
BEST_LR, BEST_DROPOUT = float(best["learning_rate"]), float(best["dropout"])
''')

md(r"""
**Observations (search).** The table ranks the four configurations by validation accuracy. A difference of a few tenths of a
percent is within the run-to-run noise of a small dataset; the notebook therefore uses the configuration with the best
validation accuracy and states that the choice is not statistically decisive. *(Fill in after running.)*
""")

# ---------------------------------------------------------------- final training
md(r"""
### Final model
Train the selected configuration with average pooling, then evaluate once on the test split.
""")

code(r'''
keras.backend.clear_session()
tf.random.set_seed(SEED)
final_model = build_model("average", dropout=BEST_DROPOUT, learning_rate=BEST_LR)
final_history = final_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=30, batch_size=64,
                                callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                                         restore_best_weights=True)],
                                verbose=2)
test_loss, test_acc = final_model.evaluate(X_test, y_test, verbose=0)
print(f"TEST  accuracy: {test_acc:.4f}   loss: {test_loss:.4f}")
''')

code(r'''
from sklearn.metrics import classification_report, confusion_matrix

y_pred = final_model.predict(X_test, verbose=0).argmax(axis=1)
print(classification_report(y_test, y_pred, target_names=LABELS, digits=3))

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(4.8, 4.2))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(NUM_CLASSES))
ax.set_yticks(range(NUM_CLASSES))
ax.set_xticklabels(LABELS)
ax.set_yticklabels(LABELS)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
ax.set_title("Confusion matrix (test)")
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.show()
''')

# ------------------------------------------------------ ablation and baselines
code(r'''
final_model.save("ps24_final_model.keras")
print("saved final model to ps24_final_model.keras")
''')

# ------------------------------------------------------ ablation and baselines
md(r"""
### Ablation and baselines
Compared on the **validation** split, using the same training settings:
- **Flatten** instead of average pooling (the ablation).
- **Majority class** (a predictor that always outputs the most frequent training topic).
- **TF-IDF + logistic regression** (a classical text-classification baseline on the same cleaned text).
""")

code(r'''
keras.backend.clear_session()
tf.random.set_seed(SEED)
model_flat = build_model("flatten", dropout=BEST_DROPOUT, learning_rate=BEST_LR)
model_flat.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=30, batch_size=64,
               callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
               verbose=0)
flat_val_loss, flat_val_acc = model_flat.evaluate(X_val, y_val, verbose=0)
avg_val_loss, avg_val_acc = final_model.evaluate(X_val, y_val, verbose=0)

majority = train_df["label"].value_counts().idxmax()
majority_val_acc = float((y_val == majority).mean())

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

tfidf = TfidfVectorizer(max_features=VOCAB_SIZE)
Xtr_tfidf = tfidf.fit_transform(train_df["clean"])
Xva_tfidf = tfidf.transform(val_df["clean"])
logreg = LogisticRegression(max_iter=1000, random_state=SEED)
logreg.fit(Xtr_tfidf, y_train)
lr_val_acc = float((logreg.predict(Xva_tfidf) == y_val).mean())

comparison = pd.DataFrame([
    {"model": "Average pooling (selected)", "validation_accuracy": round(avg_val_acc, 4)},
    {"model": "Flatten (ablation)", "validation_accuracy": round(flat_val_acc, 4)},
    {"model": "TF-IDF + logistic regression", "validation_accuracy": round(lr_val_acc, 4)},
    {"model": "Majority class", "validation_accuracy": round(majority_val_acc, 4)},
])
comparison
''')

md(r"""
**Observations (comparison).** The majority-class score shows how much the imbalance alone gives. If the network does not beat
TF-IDF + logistic regression, say so: the embedding model is then not better than a classical baseline on this data, and the
embedding is the main reason to keep it. *(Fill in after running.)*
""")

# ------------------------------------------------------ results summary and acceptance
md(r"""
### Results summary and the "decent accuracy" criterion
The assignment asks for a *decent* accuracy and loss without a number. The criterion used here is stated explicitly: the
selected network must beat the majority-class baseline on the test split by a clear margin, and must not be far below the
TF-IDF + logistic regression baseline. The numbers and the verdict are printed by the cell below.
""")

code(r'''
TEST_MARGIN = 0.10          # required gain over the majority-class test accuracy (assumption, stated here)
LR_TOLERANCE = 0.05         # allowed shortfall against the TF-IDF baseline (assumption, stated here)

test_majority_acc = float((y_test == majority).mean())
Xte_tfidf = tfidf.transform(test_df["clean"])
lr_test_acc = float((logreg.predict(Xte_tfidf) == y_test).mean())

summary = pd.DataFrame([
    {"model": "Selected network (average pooling)", "validation_accuracy": round(avg_val_acc, 4),
     "test_accuracy": round(test_acc, 4), "test_loss": round(test_loss, 4)},
    {"model": "Flatten ablation", "validation_accuracy": round(flat_val_acc, 4), "test_accuracy": None,
     "test_loss": None},
    {"model": "TF-IDF + logistic regression", "validation_accuracy": round(lr_val_acc, 4),
     "test_accuracy": round(lr_test_acc, 4), "test_loss": None},
    {"model": "Majority class", "validation_accuracy": round(majority_val_acc, 4),
     "test_accuracy": round(test_majority_acc, 4), "test_loss": None},
])
print(summary.to_string(index=False))

beats_majority = test_acc - test_majority_acc >= TEST_MARGIN
close_to_baseline = test_acc >= lr_test_acc - LR_TOLERANCE
print(f"gain over majority class: {test_acc - test_majority_acc:+.3f} (required >= {TEST_MARGIN})")
print(f"difference to TF-IDF baseline: {test_acc - lr_test_acc:+.3f} (required >= {-LR_TOLERANCE})")
print("VERDICT:", "decent accuracy (criterion met)" if (beats_majority and close_to_baseline)
      else "criterion NOT met: report this and explain the cause in the observations")
''')

md(r"""
**Observations (results summary).** State which criterion was met and by how much, and whether the network beats the classical
baseline. If it does not, say so and give the most likely reason (dataset size, short comments, three topics, or the averaging
step discarding word order). *(Fill in after running.)*
""")

# ------------------------------------------------------------------ Part 3 embeddings
md(r"""
## Part 3 – Embeddings, PCA, predictions and similarity

### 3a. Extract the embedding matrix from the model
Row *i* of the matrix is the 10-dimensional vector for the word whose index is *i*. Row 0 is padding and is excluded.
""")

code(r'''
emb_matrix = final_model.get_layer("embedding").get_weights()[0]
print("embedding matrix shape:", emb_matrix.shape, "(vocabulary size x embedding dimension)")

index2word = {i: w for w, i in tokenizer.word_index.items() if i < VOCAB_SIZE}
vocab_words = set(index2word.values())
rows = [{"index": i, "word": index2word[i], **{f"dim_{d}": float(emb_matrix[i, d]) for d in range(EMB_DIM)}}
        for i in sorted(index2word)]
embeddings_df = pd.DataFrame(rows)
embeddings_df.to_csv("word_embeddings.csv", index=False)
print("words with an embedding:", len(embeddings_df), "| saved to word_embeddings.csv")
embeddings_df.head()
''')

md(r"""
### 3b. PCA scatter plot of the word embeddings
PCA reduces the 10-dimensional vectors to 2 dimensions for plotting. The plot shows the most frequent words in the training data,
coloured by the topic in which each word is most frequent. Only the 2-D view is shown; the 10-D vectors are used for the
similarity calculations.
""")

code(r'''
from sklearn.decomposition import PCA

word_topic_counts = {}
for text, lab in zip(train_df["clean"], train_df["Topic"]):
    for w in text.split():
        word_topic_counts.setdefault(w, Counter())[lab] += 1

freq = tokenizer.word_counts
top_words = [w for w, _ in sorted(freq.items(), key=lambda kv: -kv[1])
             if w in vocab_words and w != "<OOV>"][:150]
idx = [tokenizer.word_index[w] for w in top_words]
vecs = emb_matrix[idx]

pca = PCA(n_components=2, random_state=SEED)
xy = pca.fit_transform(vecs)
print("explained variance ratio (2 components):", pca.explained_variance_ratio_.round(3),
      "| total:", round(pca.explained_variance_ratio_.sum(), 3))

colours = {lab: plt.cm.tab10(i) for i, lab in enumerate(LABELS)}
dominant = [word_topic_counts[w].most_common(1)[0][0] for w in top_words]

fig, ax = plt.subplots(figsize=(9, 7))
for lab in LABELS:
    mask = [d == lab for d in dominant]
    ax.scatter(xy[mask, 0], xy[mask, 1], s=18, color=colours[lab], label=lab, alpha=0.7)
for (x, y), w in zip(xy, top_words):
    ax.annotate(w, (x, y), fontsize=7, alpha=0.8)
ax.set_title("PCA of word embeddings (top 150 words)")
ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
ax.legend(title="most frequent in")
plt.tight_layout()
plt.show()
''')

md(r"""
**Observations (PCA).** Look for groups of words of the same colour that sit near each other. Words that are frequent in more than
one topic (for example general verbs) are expected to sit between clusters. The explained-variance ratio printed above says how much
of the 10-D structure the 2-D picture keeps; a low value means the picture is a partial view and should not be over-interpreted.
*(Fill in after running.)*
""")

# ---------------------------------------------------------- predictions
md(r"""
### Test cases (for screenshots)
| Test | What it checks | Where | Screenshot |
|---|---|---|---|
| T1 | Run Restart & Run All: no error cells | whole notebook | yes |
| T2 | Dataset profile and class counts | Part 1b | yes |
| T3 | Cleaning before and after on real comments | Part 1c | yes |
| T4 | Learning curves and early stopping | Part 2 training | yes |
| T5 | Test metrics, per-class scores, confusion matrix | Part 2 evaluation | yes |
| T6 | Acceptance verdict and baseline comparison | results summary | yes |
| T7 | PCA scatter of embeddings | Part 3b | yes |
| T8 | Predictions for description a and b with top-3 probabilities | Part 3c | yes |
| T9 | Cosine similarity for the three word pairs | Part 3d | yes |
| T10 | Prayogshala session showing use of the lab | outside the notebook | yes |

### 3c. Predict the class of the two given descriptions
Each description goes through the same cleaning, tokenising and padding as the training data. Words the model has never seen
are reported, because they contribute nothing to the prediction.
""")

code(r'''
def predict_text(text, model, top_k=3):
    clean = clean_text(text)
    seq = encode([clean])
    probs = model.predict(seq, verbose=0)[0]
    order = np.argsort(probs)[::-1][:top_k]
    unseen = [w for w in clean.split() if w not in vocab_words]
    return [(id2label[int(i)], float(probs[i])) for i in order], unseen


descriptions = {
    "a": ("The study investigates the quantum entanglement of entangled photons under extreme magnetic field "
          "conditions to test non-local hidden variable theories."),
    "b": ("The synthesis of a new polymer with enhanced conductivity properties utilized a catalyst derived from a "
          "rare-earth metal compound under high pressure."),
}
for key, text in descriptions.items():
    top, unseen = predict_text(text, final_model)
    print(f"Description {key}:")
    for lab, p in top:
        print(f"    {lab:<10} {p:.3f}")
    print("    words not in the vocabulary (ignored by the model):", unseen)
    print()
''')

md(r"""
**Observations (predictions).** Report the predicted topic and probability for each description, and judge whether the prediction
fits the content of the description (read the text yourself rather than assume an answer). A high probability with few unseen
words is more trustworthy than a low probability. *(Fill in after running.)*
""")

# ----------------------------------------------------------------- cosine similarity
md(r"""
### 3d. Cosine similarity of word pairs
Cosine similarity compares the direction of two embedding vectors: 1 means the same direction, 0 means unrelated, and negative
values mean opposite directions. Words not in the vocabulary are reported rather than replaced.
""")

code(r'''
def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


pairs = [("astronomy", "cosmology"), ("vaccine", "immunity"), ("magnetism", "ecosystem")]
rows = []
for w1, w2 in pairs:
    if w1 in vocab_words and w2 in vocab_words:
        v1 = emb_matrix[tokenizer.word_index[w1]]
        v2 = emb_matrix[tokenizer.word_index[w2]]
        rows.append({"word 1": w1, "word 2": w2, "cosine similarity": round(cosine(v1, v2), 4), "note": ""})
    else:
        missing = [w for w in (w1, w2) if w not in vocab_words]
        rows.append({"word 1": w1, "word 2": w2, "cosine similarity": None,
                     "note": "not in vocabulary: " + ", ".join(missing)})
pd.DataFrame(rows)
''')

md(r"""
**Observations (similarity).** Compare each value with what the domains suggest: astronomy and cosmology are close in meaning,
vaccine and immunity are related in biology, and magnetism and ecosystem are unrelated. With 10-dimensional embeddings trained on
about 6,000 short comments, values are noisy. If a word is missing from the vocabulary, the pair cannot be scored and the notebook
says so. *(Fill in after running.)*
""")

# ----------------------------------------------------------------- conclusions
md(r"""
## Conclusions

*(To be written after the Prayogshala run, from the observations above: the selected configuration, the test accuracy and loss,
how it compares with the baselines, what the PCA and similarity results show, and the main limitations: a small dataset, three
topics, short comments, and 10-dimensional embeddings.)*
""")

code(r'''
import platform
print("python", platform.python_version())
print("tensorflow", tf.__version__)
print("numpy", np.__version__, "| pandas", pd.__version__)
print("seed", SEED, "| vocabulary", VOCAB_SIZE, "| MAX_LEN", MAX_LEN, "| embedding dim", EMB_DIM)
print("selected learning rate", BEST_LR, "| dropout", BEST_DROPOUT)
''')


# ------------------------------------------------------------------ write the file
def to_cell(kind, text):
    lines = text.splitlines(keepends=True)
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    base = {"cell_type": kind, "metadata": {}, "id": uuid.uuid4().hex[:8], "source": lines}
    if kind == "code":
        base.update({"execution_count": None, "outputs": []})
    return base


notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    },
    "cells": [to_cell(kind, text) for kind, text in CELLS],
}

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(notebook, fh, indent=1, ensure_ascii=False)
print("written:", OUT, "| cells:", len(CELLS))
