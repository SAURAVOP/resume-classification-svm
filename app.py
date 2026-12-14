import io
import json
import re
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "resume_classifier.joblib"
META_PATH = BASE_DIR / "model_metadata.json"

# Download NLTK data into a writable temp folder on Streamlit Cloud
NLTK_DIR = Path(tempfile.gettempdir()) / "nltk_data"
NLTK_DIR.mkdir(parents=True, exist_ok=True)
if str(NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DIR))

for pkg in ("stopwords", "wordnet", "omw-1.4"):
    try:
        nltk.download(pkg, download_dir=str(NLTK_DIR), quiet=True)
    except Exception:
        pass

try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    STOP_WORDS = set(ENGLISH_STOP_WORDS)

_lemmatizer = WordNetLemmatizer()
try:
    _lemmatizer.lemmatize("testing")
    USE_LEMMATIZER = True
except LookupError:
    USE_LEMMATIZER = False

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")


def basic_clean(text: str) -> str:
    t = str(text)
    t = EMAIL_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = PHONE_RE.sub(" ", t)
    t = t.lower()
    t = re.sub(r"[^a-z0-9+#.\s-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def lemmatize_docs(docs: list[str]) -> list[str]:
    cleaned_docs = []
    for doc in docs:
        tokens = []
        for tok in str(doc).split():
            if tok not in STOP_WORDS and len(tok) > 1:
                tokens.append(_lemmatizer.lemmatize(tok) if USE_LEMMATIZER else tok)
        cleaned_docs.append(" ".join(tokens))
    return cleaned_docs


def extract_text(uploaded_file) -> str:
    ext = Path(uploaded_file.name).suffix.lower()
    data = uploaded_file.getvalue()

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if ext == ".docx":
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        words = [el.text for el in root.iter() if el.tag.endswith("}t") and el.text]
        return " ".join(words)

    if ext == ".txt":
        return data.decode("utf-8", errors="ignore")

    return ""


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    return model, meta


st.set_page_config(page_title="Resume Classification", layout="centered")
st.title("Resume Classification (Linear SVM)")
st.write("Upload a `.pdf`, `.docx`, or `.txt` resume—or paste resume text—to predict the job role.")

model, meta = load_model()

if meta:
    with st.expander("Model Details"):
        st.json(meta)

uploaded_file = st.file_uploader("Upload Resume", type=["pdf", "docx", "txt"])
pasted_text = st.text_area("Or paste resume text here", height=200)

if st.button("Predict Category", type="primary"):
    raw_text = extract_text(uploaded_file) if uploaded_file is not None else pasted_text

    if not raw_text or not raw_text.strip():
        st.warning("Please upload a resume file or paste resume text first.")
    else:
        cleaned = lemmatize_docs([basic_clean(raw_text)])[0]
        prediction = model.predict([cleaned])[0]
        scores = model.decision_function([cleaned])[0]

        st.success(f"**Predicted Category:** {prediction}")

        scores_df = (
            pd.DataFrame({
                "Category": model.classes_,
                "Decision Score": [round(float(s), 4) for s in scores],
            })
            .sort_values("Decision Score", ascending=False)
            .reset_index(drop=True)
        )
        st.subheader("Decision Function Scores")
        st.dataframe(scores_df, use_container_width=True)