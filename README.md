# Disaster Tweets NLP Classifier

Binary text classification project that detects whether a tweet describes a real disaster (`1`) or not (`0`), combining classic NLP preprocessing, a Bigram N-Gram language model with Laplace smoothing, and a benchmark comparison across multiple feature-extraction and machine-learning pipelines.

## Dataset

- **Source:** [Kaggle – Disaster Tweets](https://www.kaggle.com/datasets/vstepanenko/disaster-tweets) (`tweets.csv`)
- **Size:** `11,370` rows × `5` columns (`id`, `keyword`, `location`, `text`, `target`)
- **Missing values:** `3,418` missing in `location`; `0` missing in `id`, `keyword`, `text`, and `target`
- **Class distribution (imbalanced):**
  - `0` (Not Disaster): `9,256` (`81.41%`)
  - `1` (Disaster): `2,114` (`18.59%`)
- **Data quality note:** After stripping URLs, some tweets collapse into duplicate cleaned text (for example, rows `2` and `3` both become `arsonist set car ablaz dealership`). In addition, `7` rows become empty after cleaning and are removed, leaving **`11,363`** valid tweets (`9,090` train / `2,273` test using an `80/20` stratified split with `random_state=42`).

## Methodology

1. **Text Preprocessing (`NLTK` + `Regex`):**
   - Remove URLs, `@mentions`, `#` symbols, numbers, and punctuation; convert text to lowercase.
   - Tokenize with `word_tokenize`.
   - Remove English stopwords while **preserving negation words** (`not`, `no`, `nor`, `never`).
   - Apply **Porter Stemming** (`PorterStemmer`) for faster normalization and a smaller vocabulary.
2. **N-Gram Language Model (Markov Assumption):**
   - Extract per-tweet Bigrams and Trigrams with sentence boundary markers (`<s>`, `</s>`).
   - Compute sentence probabilities step-by-step using a Bigram model with **Laplace (Add-1) Smoothing** to handle unseen pairs.
3. **Feature Extraction (`max_features=5000`):**
   - **Bag of Words (`CountVectorizer`)**
   - **TF-IDF (`TfidfVectorizer`)**
   - Fitted on the training split only (`fit_transform` on train, `transform` on test) to avoid data leakage.
4. **Model Training & Comparison:**
   - Evaluated `Logistic Regression`, `Logistic Regression (class_weight="balanced")`, `Multinomial Naive Bayes`, and `Linear SVC` on both feature sets.
   - Reported `Accuracy`, `Precision`, `Recall`, `F1-Score`, and Confusion Matrices (focusing on `F1-Score` and `Recall` due to class imbalance).

## Results (Test Set: 2,273 tweets — 1,850 class `0`, 423 class `1`)

| Features | Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **BOW** | **Multinomial NB** | **0.8812** | 0.6852 | 0.6690 | **0.6770** |
| BOW | Logistic Regression (Balanced) | 0.8619 | 0.6083 | 0.7234 | 0.6609 |
| TF-IDF | Logistic Regression (Balanced) | 0.8548 | 0.5850 | **0.7565** | 0.6598 |
| TF-IDF | Linear SVC | 0.8781 | 0.7226 | 0.5603 | 0.6312 |
| BOW | Logistic Regression | 0.8781 | 0.7386 | 0.5343 | 0.6200 |
| BOW | Linear SVC | 0.8548 | 0.6099 | 0.6099 | 0.6099 |
| TF-IDF | Logistic Regression | 0.8658 | 0.8105 | 0.3641 | 0.5024 |
| TF-IDF | Multinomial NB | 0.8619 | **0.8428** | 0.3168 | 0.4605 |

### Key Takeaways

- **Best overall balance:** `BOW + Multinomial NB` achieved both the highest `F1-Score` (`0.6770`) and highest `Accuracy` (`0.8812`). Because Multinomial Naive Bayes models discrete word counts, it outperformed `TF-IDF + Multinomial NB` by `+0.2165` in `F1-Score`.
- **Best disaster detection (`Recall`):** `TF-IDF + Logistic Regression (Balanced)` captured the highest share of real disasters (`Recall = 0.7565`, vs. `0.3641` unweighted).
- **Why `Accuracy` alone is misleading:** Unweighted `TF-IDF` models scored above `86%` accuracy with high precision (`>0.81`), yet missed over `63%` of actual disaster tweets. Adding `class_weight="balanced"` improved `TF-IDF + Logistic Regression` by `+0.3924` in `Recall` and `+0.1574` in `F1-Score`.

## How to Run

1. Download `tweets.csv` from the Kaggle link above.
2. Open `disaster-tweets-nlp-classifier.ipynb` in Google Colab (or Jupyter Notebook).
3. Upload `tweets.csv` to the working directory.
4. Run all cells (`Runtime` → `Run all`).

**Main dependencies:** `pandas`, `nltk`, `scikit-learn`, `matplotlib`, `seaborn`

## Future Improvements

- Deduplicate tweets after URL stripping before the train/test split to prevent near-duplicate leakage.
- Experiment with word/character n-grams (`ngram_range=(1, 2)`) and decision-threshold tuning.
- Fine-tune a transformer model (e.g., DistilBERT) for contextual disambiguation between literal and metaphorical disaster wording.
- Wrap the best pipeline in a lightweight Streamlit demo app.
