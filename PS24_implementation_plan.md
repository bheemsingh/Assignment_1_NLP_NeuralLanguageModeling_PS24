# PS24 – Word Embeddings and Text Classification: Implementation Plan

Source: `NL\task_PS24.pdf` (sensitivity label checked first: none found).
Date of plan: 4 Dec 2026. Submission deadline: **not stated in the PDF** (see section 9).

---

## 1. What the assignment asks for

Train a feedforward network that classifies science text **and** learns word embeddings at the same time, using `ScienceTopics.csv`.

| Part | Requirement | Marks |
|---|---|---|
| 1 | (a) Load the dataset. (b) EDA: number of samples, number of categories, samples per category, bar chart. (c) Clean text: lowercase, remove punctuation, special characters and numbers. (d) Tokenisation, encoding, vectorisation. (e) Extract features and labels. | 3 |
| 2 | Feedforward network: 1 Embedding layer of shape (?, 10); 3 Dense layers of 100 neurons with ReLU; 1 output Dense layer with a suitable activation. Compile and train to a decent accuracy / loss. | 3 |
| 3 | Extract the embedding vectors from the model (1). Scatter plot of the embeddings using PCA (1). Predict the class of two given descriptions (1). Cosine similarity of three word pairs: Astronomy/Cosmology, Vaccine/Immunity, Magnetism/Ecosystem (1). | 4 |

**Deliverables**
- One Jupyter notebook: source code plus the output of every cell. **No error cells; every cell must run.** Team members' names and BITS IDs at the top.
- Observation and inference for each question. Techniques without justification earn no marks.
- Screenshots: test cases showing inferences and predictions, and screenshots showing use of the BITS CSIS / Prayogshala labs.
- Jupyter only: other Python IDEs are not graded. Prayogshala is preferred; if it fails, attach a screenshot of the problem and use another platform.
- Queries go to the course LF, Ajay Naik.

---

## 2. Blockers before coding

| # | Blocker | Owner | Effect if not resolved |
|---|---|---|---|
| B1 | **`ScienceTopics.csv` is not in `NL\`.** The PDF says it is "uploaded to the problem statement", so it must be downloaded from the course portal. | You | Nothing in Parts 1–3 can run. |
| B2 | **Team names and BITS IDs** of all members are required in the notebook. | You | Notebook incomplete. |
| B3 | **Tooling.** TensorFlow / Keras is not installed here, and Jupyter is missing. Local Python is 3.8, which limits TensorFlow to older versions. | Me + you | Plan assumes Prayogshala (preferred) or Google Colab. Local installs are a fallback. |
| B4 | **Submission deadline** is not in the PDF. | You | Timeline in section 8 is provisional. |

---

## 3. Design decisions (stated as assumptions in the notebook)

The PDF allows changes "as long as the assumptions are stated clearly". Chosen defaults:

1. **Embedding shape "(,10)"** is read as: embedding dimension **10** per token, with input length = fixed sequence length (padding). Input length is set from the data (95th percentile of token counts), not hard-coded.
2. **Feedforward input.** An embedding gives one vector per token, but Dense layers need a fixed vector per document. Default: `GlobalAveragePooling1D` after the Embedding. Ablation: `Flatten`. The inference compares both.
3. **Network.** Embedding(10) → GlobalAveragePooling1D → Dense(100, ReLU) ×3 → Dense(K, softmax), where K = number of categories. Optional Dropout between blocks to limit overfitting, reported as a choice.
4. **Loss and labels.** Integer labels with `sparse_categorical_crossentropy`, Adam optimiser, early stopping on validation loss.
5. **Vocabulary.** Top N words by frequency (N chosen from the EDA, default 10,000), with an OOV token. Padding and truncation set from the training split only.
6. **Splits.** Stratified train / validation / test with a fixed random seed (42). The test split is used only once, for the final report.
7. **Hyper-parameter tuning.** A small, documented search (embedding dimension is fixed at 10 by the PDF; tune learning rate, batch size, dropout). Every trial and its validation score is shown in the notebook.
8. **Baseline.** A majority-class predictor and a TF-IDF + logistic regression model. They show whether the network's accuracy is meaningful.

---

## 4. Build steps

### Part 1 – Data preparation
1. Load the CSV with pandas. Check columns, missing values, duplicates.
2. EDA: number of rows, number of categories, samples per category as a sorted bar chart. Observation: class balance and whether any category is rare.
3. Clean: lowercase; remove punctuation, special characters and digits with regular expressions. Show a before/after example.
4. Tokenise (whitespace after cleaning), build the vocabulary from the training split, encode to integer sequences, pad to the chosen length.
5. Encode labels to integers; keep the mapping. Build the feature matrix and label vector.

### Part 2 – Model
6. Build the network as in section 3. Print `model.summary()`.
7. Compile (Adam, sparse categorical cross-entropy, accuracy metric).
8. Train with early stopping. Plot training and validation loss and accuracy. Observation: fit, over- or under-fitting.
9. Evaluate on the test split: accuracy, loss, per-class precision, recall and F1, confusion matrix.
10. Run the ablation (Flatten vs average pooling) and the baselines, and state which is best and why.

### Part 3 – Embeddings and predictions
11. Extract the Embedding layer weights (vocabulary × 10) and save them.
12. PCA from 10 to 2 dimensions. Scatter plot of the most frequent words (e.g., top 100–200), labelled. Observation: whether words of the same category cluster together. Report the explained variance ratio, since the 2-D view discards information.
13. Predict the category of the two given descriptions. Show the top-3 classes with probabilities. Check which words are out-of-vocabulary, since OOV words are ignored by the model.
14. Cosine similarity for the three word pairs from the embedding matrix. Check each word is in the vocabulary; if not, say so instead of guessing. Observation: compare values with intuition (e.g., Astronomy/Cosmology should be high; Magnetism/Ecosystem should be low), and note that 10-dimensional embeddings trained on one dataset are noisy.

### Notebook structure
- Title cell with team names and BITS IDs.
- Sections for Part 1, Part 2, Part 3, with a markdown observation cell after each question.
- A conclusions section.
- Fixed random seeds; all cells run top-to-bottom with no errors ("Restart & Run All" check).

---

## 5. Test cases to show in screenshots

- Full run, top to bottom, no errors.
- Test-set metrics and confusion matrix.
- The two description predictions with their top-3 probabilities.
- The three cosine similarity values.
- The PCA scatter plot.
- The BITS CSIS / Prayogshala lab session (required, and needs your screenshot).

---

## 6. Risks

| Risk | Mitigation |
|---|---|
| Dataset file missing or in an unexpected format | Check columns on load; stop with a clear message rather than guessing |
| Embeddings from 10 dimensions and a small dataset give noisy similarities | State it as an observation; compare with a larger or pre-trained embedding only as an extra, clearly labelled |
| Test words are out of vocabulary | Report it; do not substitute a word silently |
| Notebook has an error cell | Restart & Run All before submitting |
| TensorFlow version incompatible with local Python 3.8 | Use Prayogshala or Colab; document the environment in the notebook |

---

## 7. Deliverables checklist

- [ ] `PS24.ipynb` executed, no error cells, team names and BITS IDs at the top.
- [ ] Observation and inference cell for every question.
- [ ] EDA bar chart.
- [ ] Training curves; test metrics; confusion matrix; ablation and baseline table.
- [ ] Embedding PCA scatter plot.
- [ ] Predictions for the two descriptions.
- [ ] Cosine similarity for the three pairs.
- [ ] Screenshots: test cases and inferences; BITS CSIS / Prayogshala lab use.
- [ ] Packaged as the submission format (the PDF does not specify the archive name; ask Ajay Naik or check the portal).

---

## 8. Timeline (provisional, pending B1 and B4)

| Dates (2026) | Work |
|---|---|
| 4–6 Dec | Get dataset and team details (B1, B2); set up Prayogshala or Colab (B3). Part 1. |
| 7–9 Dec | Part 2: model, training, evaluation, ablation, baselines. |
| 10–11 Dec | Part 3: embeddings, PCA, predictions, cosine similarity. |
| 12 Dec | Restart & Run All; screenshots; observations written. |
| 13 Dec | Final review and submission (adjust to the actual deadline). |

---

## 8a. Status (4 Dec 2026)

- Team name: **PS-04**. Member names and BITS IDs: placeholders in the notebook (you said to ignore IDs for now).
- Dataset: `NL\ScienceTopics.csv` present (8,695 rows; columns Id, Comment, Topic; 3 topics).
- Notebook built: `NL\PS-04_PS24_Word_Embeddings.ipynb` (46 cells), generated by `NL\build_ps24_notebook.py`.
- Part 1 (data preparation) run locally with pandas and scikit-learn only: no errors.
  - Cleaning: literal `\n` sequences converted to spaces; punctuation, special characters and digits removed.
  - Conflicting labels: 23 cleaned texts (281 rows) carrying two topics, all removed before splitting.
  - Duplicates: 542 extra copies removed. Final rows for modelling: 7,859.
  - Split 70/15/15, stratified: 5,501 / 1,179 / 1,179. Padding length 120 (95th percentile of training length).
- Parts 2 and 3 (TensorFlow, PCA, predictions, cosine similarity) written but **not executed here**: TensorFlow is not installed and you asked for no installs. They will run on Prayogshala.
- Observation cells contain "*(Fill in after running)*" markers. These must be replaced with real observations after the Prayogshala run.
- Screenshots (test cases, inferences, predictions, lab use) are still to be taken on Prayogshala.

## 8b. Review against the PDF (4 Dec 2026), and what was added

| Requirement (PDF) | Status in the notebook | Notes |
|---|---|---|
| 1a Load the dataset | Done | Path relative to the notebook folder |
| 1b EDA: samples, categories, distribution, bar chart | Done | Bar chart colours generated, not hard-coded to three topics |
| 1c Lowercase, remove punctuation, special characters, numbers | Done | Literal `\n` also handled; apostrophes become spaces (e.g. "can t") |
| 1d Tokenisation, encoding, vectorisation | Done | Integer encoding fitted on training split only; TF-IDF used as a baseline |
| 1e Features and labels | Done | X and y arrays for all three splits |
| 2 Embedding (,10) + 3 x Dense(100, ReLU) + output | Done | Reading of "(,10)" stated as an assumption |
| 2 Compile and train to decent accuracy / loss | Done, plus an explicit criterion | Verdict cell: beat majority by 0.10 on test, within 0.05 of TF-IDF baseline |
| 3 Extract embedding vectors | Done | Saved to `word_embeddings.csv` |
| 3 PCA scatter plot | Done | Top 150 words, coloured by dominant topic, explained variance printed |
| 3 Predict two descriptions | Done | Top-3 probabilities; unseen words reported |
| 3 Cosine similarity of three pairs | Done | Out-of-vocabulary words reported, not replaced |
| Observation and inference for each question | **Markers only (7)** | Must be written after the Prayogshala run |
| Team names and BITS IDs | Placeholders | Names and IDs to be filled in |
| No error cells, all cells executable | Partly checked | Parse check and Part 1 run passed; Parts 2–3 need the Prayogshala run |
| Screenshots of test cases and inferences | Checklist added (T1–T10) | Screenshots to be taken |
| Screenshots of BITS CSIS / Prayogshala lab use | Checklist item T10 | Your screenshot |

### Changes made in this review
1. Added a results summary and an explicit "decent accuracy" verdict, with the two thresholds stated as assumptions.
2. Added a test-case table (T1–T10) for the screenshots.
3. Saved the trained model (`ps24_final_model.keras`) and the embeddings (`word_embeddings.csv`).
4. Seeded Python, NumPy and TensorFlow together (`tf.keras.utils.set_random_seed`); GPU/CPU kernels can still differ slightly, which the notebook should mention.
5. Removed hard-coded three-colour lists from the bar chart and the PCA plot.
6. Fixed a bar-chart colour bug found by running Part 1 locally.

### Checks done here (no installs)
- All 23 code cells parse (`ast`).
- Part 1 (9 cells) re-run on the real `ScienceTopics.csv`: no errors.
- Parts 2–3 are not run here (TensorFlow not installed; installs were not allowed).

### Still to do
- Run Restart & Run All on Prayogshala; fix any runtime error it shows.
- Replace the 7 observation markers with observations from the results.
- Fill in team names and BITS IDs (IDs ignored for now).
- Take screenshots T1–T10.
- Package the submission (archive format still to be confirmed).

## 9. Items I need from you

1. **Upload `ScienceTopics.csv`** (or confirm the exact file name and where it came from).
2. **Team names and BITS IDs** of every member, one per line.
3. **Platform:** Prayogshala (preferred), or Google Colab if Prayogshala fails? Tell me which you can access so I can plan around it.
4. **Submission deadline and archive name**, if known.
5. **Confirm the design decisions in section 3**, especially the reading of "(,10)" and the average-pooling choice.
