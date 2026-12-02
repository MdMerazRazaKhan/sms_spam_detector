from pathlib import Path
import string
import numpy as np
import pandas as pd
import pickle
import nltk
import urllib.request
import zipfile
import io
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = Path(__file__).resolve().parent

# Download NLTK data
for resource in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(resource, quiet=True)

print("Downloading dataset zip...")
urls = [
    "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip",
    "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/main/enron_spam_data.zip"
]

zip_data = None
for url in urls:
    try:
        print(f"Trying download from {url}...")
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response:
            zip_data = response.read()
        print("Download successful!")
        break
    except Exception as e:
        print(f"Failed to download from {url}: {e}")

if zip_data is None:
    raise ValueError("Failed to download dataset zip from all candidate URLs.")

print("Extracting and loading CSV...")
with zipfile.ZipFile(io.BytesIO(zip_data)) as z:
    csv_filename = [name for name in z.namelist() if name.endswith('.csv')][0]
    df = pd.read_csv(z.open(csv_filename))

# Clean dataset
df = df.dropna(subset=['Message', 'Spam/Ham'])

# Balance dataset to exactly 15,000 ham and 15,000 spam
print("Balancing dataset (15,000 ham, 15,000 spam)...")
df_ham = df[df['Spam/Ham'].str.lower() == 'ham'].sample(15000, random_state=42)
df_spam = df[df['Spam/Ham'].str.lower() == 'spam'].sample(15000, random_state=42)
df_balanced = pd.concat([df_ham, df_spam]).sample(frac=1, random_state=42).reset_index(drop=True)

# Preprocessing
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))
punctuation_set = set(string.punctuation)

def transform_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    y = [ps.stem(token) for token in tokens if token.isalnum() and token not in stop_words and token not in punctuation_set]
    return " ".join(y)

print("Preprocessing messages (this might take a few minutes)...")
from tqdm import tqdm
tqdm.pandas()
df_balanced['transformed_text'] = df_balanced['Message'].progress_apply(transform_text)
df_balanced['num_characters'] = df_balanced['Message'].apply(lambda x: len(str(x)))

# Map label: spam -> 1, ham -> 0
df_balanced['label'] = df_balanced['Spam/Ham'].apply(lambda x: 1 if x.lower() == 'spam' else 0)

# Build features
print("Fitting TF-IDF Vectorizer...")
tfidf = TfidfVectorizer(max_features=3000)
X_tfidf = tfidf.fit_transform(df_balanced['transformed_text']).toarray()
X_chars = df_balanced['num_characters'].values.reshape(-1, 1)
X = np.hstack((X_tfidf, X_chars))
y = df_balanced['label'].values

# Split and train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training MultinomialNB...")
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Save models
print("Saving model and vectorizer...")
with open(BASE_DIR / 'model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open(BASE_DIR / 'vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

print("Done! model.pkl and vectorizer.pkl updated successfully.")
