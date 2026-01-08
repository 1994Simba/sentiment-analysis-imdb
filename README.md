# Sentiment Analysis on IMDB Movie Reviews

## Project Overview
This project implements a sentiment analysis system on the IMDB movie reviews dataset.  
The goal is to classify movie reviews as **positive** or **negative** using a supervised machine learning model.

The pipeline includes:
- Data loading from a publicly available dataset
- Text preprocessing
- Feature extraction using TF-IDF
- Model training with Logistic Regression
- Evaluation on a held-out test set
- A prediction function for new, custom reviews

---

## Dataset

- **Source:** IMDB movie reviews dataset (50,000 reviews)
- **Train set:** 25,000 labeled reviews (positive/negative)
- **Test set:** 25,000 labeled reviews
- **Task:** Binary sentiment classification  
  - `1` → Positive  
  - `0` → Negative  

The raw data is stored under the `data/` directory (or can be downloaded separately if excluded from the repo).

---

## Preprocessing

The following preprocessing steps are applied:

- Lowercasing text  
- Removing HTML tags  
- Removing punctuation  
- Normalizing whitespace  
- Removing English stopwords (via TF-IDF’s `stop_words="english"`)

Text is then transformed into numerical features using **TF-IDF** with:
- `max_features=20000`
- `ngram_range=(1, 2)` (unigrams + bigrams)

---

## Model

The main model used is:

- **Logistic Regression**
  - `max_iter=200`

This is a supervised learning algorithm trained on labeled IMDB reviews.

---

## Performance

The model is evaluated on the test set (25,000 reviews).

- **Accuracy:** `0.87996`

A detailed classification report (precision, recall, F1-score) is generated in the notebook.

---

## Project Structure

```text
Sentiment_analysis_project_new/
├── data/                 # IMDB dataset (may be excluded from GitHub)
├── notebooks/            # Jupyter notebooks (exploration, modeling)
├── src/                  # Source code (if modularized)
├── models/               # Saved models (optional)
├── outputs/              # Generated outputs (optional)
├── .venv/                # Virtual environment (excluded from Git)
└── README.md             # Project description
