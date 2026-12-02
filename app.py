from pathlib import Path
import string
import pickle
import numpy as np
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

BASE_DIR = Path(__file__).resolve().parent

# Configure streamlit page
st.set_page_config(page_title="IntelliSpam | Premium Spam Detector", page_icon="🛡️", layout="centered")

# -------- Premium Styles --------
st.markdown("""
<style>
/* Import Outfit Font */
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

/* Global Font Override */
.stApp, html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif !important;
}

/* Page Background Gradient */
.stApp {
    background: radial-gradient(circle at top right, #1e1b4b, #0f172a, #020617) !important;
    color: #f8fafc !important;
}

/* Title & Subtitle Styling */
.title {
    text-align: center;
    font-size: 50px;
    font-weight: 800;
    background: linear-gradient(135deg, #38bdf8, #818cf8, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-top: 10px;
    margin-bottom: 5px;
    letter-spacing: -1px;
    animation: fadeInDown 0.8s ease;
}

.subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 16px;
    font-weight: 400;
    margin-bottom: 35px;
    animation: fadeInUp 0.8s ease;
}

/* Glassmorphic Container wrapping st.container(border=True) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(30, 41, 59, 0.45) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border-radius: 20px !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    padding: 26px !important;
    box-shadow: 0 10px 40px 0 rgba(0, 0, 0, 0.35) !important;
    margin-bottom: 25px !important;
    animation: scaleIn 0.7s ease;
}

/* Custom styles for Streamlit Text Area */
div[data-baseweb="textarea"] {
    background-color: rgba(15, 23, 42, 0.5) !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    border-radius: 12px !important;
    transition: all 0.3s ease !important;
}

div[data-baseweb="textarea"]:focus-within {
    border-color: #6366f1 !important;
    box-shadow: 0 0 12px rgba(99, 102, 241, 0.35) !important;
}

textarea {
    color: #f8fafc !important;
    font-size: 16px !important;
    line-height: 1.6 !important;
}

/* Label styling */
label[data-testid="stWidgetLabel"] p {
    color: #cbd5e1 !important;
    font-weight: 500 !important;
    font-size: 15px !important;
    margin-bottom: 8px !important;
}

/* Custom character count style */
.char-count {
    color: #64748b;
    font-size: 13px;
    text-align: right;
    margin-top: 5px;
    font-weight: 500;
}

/* Button style */
.stButton button {
    background: linear-gradient(135deg, #3b82f6, #6366f1, #8b5cf6) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 14px 28px !important;
    font-weight: 600 !important;
    font-size: 17px !important;
    letter-spacing: 0.5px !important;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.3) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    width: 100% !important;
    margin-top: 10px !important;
}

.stButton button:hover {
    background: linear-gradient(135deg, #2563eb, #4f46e5, #7c3aed) !important;
    box-shadow: 0 6px 25px rgba(99, 102, 241, 0.5) !important;
    transform: translateY(-2px) !important;
}

.stButton button:active {
    transform: translateY(1px) !important;
}

/* Spam Result Styling */
.result-spam {
    margin-top: 30px;
    padding: 25px;
    border-radius: 16px;
    text-align: center;
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.15), rgba(185, 28, 28, 0.2)) !important;
    border: 1px solid rgba(239, 68, 68, 0.45) !important;
    box-shadow: 0 8px 30px 0 rgba(239, 68, 68, 0.15) !important;
    animation: slideInUp 0.5s cubic-bezier(0.16, 1, 0.3, 1);
}

.result-spam h2 {
    color: #f87171 !important;
    font-weight: 800 !important;
    font-size: 24px !important;
    margin-bottom: 8px !important;
}

.result-spam p {
    color: #fca5a5 !important;
    font-size: 15px !important;
    margin: 0 !important;
}

/* Safe Result Styling */
.result-safe {
    margin-top: 30px;
    padding: 25px;
    border-radius: 16px;
    text-align: center;
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.15), rgba(4, 120, 87, 0.2)) !important;
    border: 1px solid rgba(16, 185, 129, 0.45) !important;
    box-shadow: 0 8px 30px 0 rgba(16, 185, 129, 0.15) !important;
    animation: slideInUp 0.5s cubic-bezier(0.16, 1, 0.3, 1);
}

.result-safe h2 {
    color: #34d399 !important;
    font-weight: 800 !important;
    font-size: 24px !important;
    margin-bottom: 8px !important;
}

.result-safe p {
    color: #6ee7b7 !important;
    font-size: 15px !important;
    margin: 0 !important;
}

/* Keyframes */
@keyframes fadeInDown {
    from { opacity: 0; transform: translateY(-25px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(25px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes scaleIn {
    from { opacity: 0; transform: scale(0.96); }
    to { opacity: 1; transform: scale(1); }
}

@keyframes slideInUp {
    from { opacity: 0; transform: translateY(30px); }
    to { opacity: 1; transform: translateY(0); }
}
</style>
""", unsafe_allow_html=True)

# -------- Title Header --------
st.markdown('<div class="title">IntelliSpam</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered SMS & Email Spam Classifier trained on 30,000 balanced records</div>', unsafe_allow_html=True)

# -------- Form Card --------
with st.container(border=True):
    input_sms = st.text_area(
        "Enter your message below:",
        height=150,
        placeholder="Paste email content or text message here...",
    )
    char_count = len(input_sms)
    st.markdown(f'<div class="char-count">{char_count} characters</div>', unsafe_allow_html=True)
    predict = st.button("✈ Analyze Message")

# -------- Text Processing & Model Loading --------
@st.cache_resource
def load_nlp_tools():
    """Download required NLTK corpora once and return stemmer and stopword set."""
    for resource in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(resource, quiet=True)
    return PorterStemmer(), set(stopwords.words("english")), set(string.punctuation)

ps, stop_words, punctuation_set = load_nlp_tools()

def transform_text(text: str) -> str:
    """Lowercase, tokenize, remove stopwords/punctuation, and Porter-stem text."""
    tokens = nltk.word_tokenize(text.lower())
    cleaned = [
        ps.stem(token)
        for token in tokens
        if token.isalnum() and token not in stop_words and token not in punctuation_set
    ]
    return " ".join(cleaned)

@st.cache_resource
def load_model_files():
    """Load the serialized TF-IDF vectorizer and MultinomialNB classifier."""
    with open(BASE_DIR / "vectorizer.pkl", "rb") as vec_file:
        tfidf = pickle.load(vec_file)
    with open(BASE_DIR / "model.pkl", "rb") as model_file:
        model = pickle.load(model_file)
    return tfidf, model

try:
    tfidf, model = load_model_files()
except Exception as e:
    st.error(f"Error loading model files: {e}. Please ensure you have run train_model.py first.")
    st.stop()

# -------- Prediction Logic --------
if predict:
    if not input_sms.strip():
        st.warning("Please enter a valid message to analyze.")
    else:
        with st.spinner("Analyzing text patterns..."):
            # 1. Transform text
            transform_sms = transform_text(input_sms)

            # 2. Extract TF-IDF features
            vector_input = tfidf.transform([transform_sms])

            # 3. Extract character count
            num_characters = len(input_sms)

            # 4. Concatenate features
            final_input = np.hstack(
                (vector_input.toarray(), np.array([num_characters]).reshape(-1, 1))
            )

            # 5. Predict class and confidence
            result = model.predict(final_input)[0]
            confidence = model.predict_proba(final_input)[0][int(result)] * 100

            # 6. Display Result
            if result == 1:
                st.markdown(f"""
                <div class="result-spam">
                <h2>🛡️ Spam Detected ({confidence:.1f}% confidence)</h2>
                <p>Caution! This message matches patterns commonly found in spam, phishing, or unsolicited marketing.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-safe">
                <h2>✅ Legitimate Message ({confidence:.1f}% confidence)</h2>
                <p>This message looks safe. No malicious or spam-like patterns were detected.</p>
                </div>
                """, unsafe_allow_html=True)