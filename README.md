# IntelliSpam — SMS & Email Spam Classifier

An NLP-powered web application built with **Python**, **NLTK**, **Scikit-Learn**, and **Streamlit** to classify SMS and email messages as **Spam** or **Legitimate (Ham)** in real time.

## Key Features
- **Balanced 30,000-Message Training Set**: Sampled evenly from the Enron Spam dataset (**15,000 spam** and **15,000 ham**).
- **NLP Preprocessing Pipeline**: Lowercasing, NLTK tokenization (`punkt` / `punkt_tab`), alphanumeric filtering, English stopword & punctuation removal, and Porter stemming.
- **Combined Feature Space**: **3,000-feature TF-IDF** vectors concatenated with message character count, trained with **Multinomial Naive Bayes (`MultinomialNB`)**.
- **Model Performance** (80/20 split, 6,000 test messages): **96.05% accuracy**, **0.96** precision, recall, and F1-score across both classes.
- **Glassmorphic Streamlit UI**: Custom CSS styling with cached model/NLTK loading (`@st.cache_resource`), live character counter, and prediction confidence percentages.

## Project Structure
- `app.py` — Streamlit web application and inference pipeline
- `train_model.py` — Dataset download, balancing, preprocessing, training, and evaluation script
- `model.pkl` — Trained `MultinomialNB` classifier (`scikit-learn==1.8.0`)
- `vectorizer.pkl` — Fitted `TfidfVectorizer(max_features=3000)`
- `requirements.txt` — Python package dependencies
- `nltk.txt` — Required NLTK corpora (`punkt`, `punkt_tab`, `stopwords`)

## Running Locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

To retrain `model.pkl` and `vectorizer.pkl` from scratch:

```bash
python train_model.py
```
