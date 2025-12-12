import streamlit as st
import numpy as np
import joblib
import pandas as pd

import spacy
from sentence_transformers import SentenceTransformer

from utils import build_numeric_feature_vector

st.set_page_config(
    page_title="Cognitive Complexity Estimator",
    page_icon="",
    layout="wide",
)

background_css = """
<style>
.block-container {
    padding-top: 3rem;
    padding-bottom: 3rem;
    max-width: 1100px;
}

h1, h2, h3 {
    font-weight: 600 !important;
    letter-spacing: -0.5px;
}

div[data-testid="stMarkdownContainer"] {
    font-size: 1.05rem;
}

textarea {
    border-radius: 12px !important;
}
input, select {
    border-radius: 10px !important;
}

.stButton>button {
    background-color: #0071e3;
    color: white;
    border-radius: 12px;
    padding: 0.6rem 1.2rem;
    font-weight: 500;
    border: none;
}
.stButton>button:hover {
    background-color: #0a84ff;
}

.stAlert, .stSuccess, .stInfo, .stError {
    border-radius: 12px !important;
    background-color: #f5f5f7 !important;
}

section[data-testid="stSidebar"] {
    background: rgba(245, 245, 247, 0.92) !important;
    -webkit-backdrop-filter: blur(18px);
    backdrop-filter: blur(18px);
}
</style>
"""
st.markdown(background_css, unsafe_allow_html=True)

TARGET_COLS = ["BT_easiness", "Flesch-Reading-Ease", "SMOG Readability"]

# Interpretation logic

def interpret_scores(y_pred):
    bt, flesch, smog = [float(x) for x in y_pred]

    if flesch >= 80:
        level = "Elementary"
    elif flesch >= 50:
        level = "Intermediate"
    else:
        level = "Advanced"

    explanation = f"""
### Understanding Each Score

### BT_easiness
A corpus-based easiness index derived from the CLEAR dataset.
Higher values indicate easier texts.
Lower values indicate harder texts.

### Flesch Reading Ease
A readability score on a 0–100 scale based on sentence length and syllables per word.
90–100: very easy
60–70: standard
0–30: difficult
Predicted score: {flesch:.1f}

### SMOG Readability
An estimate of the years of education needed to understand the text.
6–8: middle school
9–12: high school
13+: undergraduate level and above
Predicted score: {smog:.1f}

### Estimated Level
{level}
"""

    suggestions_up = """
### Increasing Complexity (to move toward advanced)

1. Use more complex sentence structures, including subordinate clauses and relative clauses.
2. Increase lexical sophistication by incorporating more abstract or technical vocabulary.
3. Add more information density by connecting ideas with cause, contrast, or consequence.
4. Introduce discourse markers such as "however", "therefore", "in contrast".
5. Reduce redundancy and rely on implied meaning when appropriate.
"""

    suggestions_down = """
### Reducing Complexity (to move toward elementary or intermediate)

1. Shorten long sentences and use simpler structures.
2. Replace uncommon or technical terms with more frequent, familiar words.
3. Avoid nested clauses and keep one main idea per sentence.
4. Use simple connectors such as "because", "but", "so".
5. Provide explicit explanations rather than relying on inference.
"""

    return level, explanation, suggestions_up, suggestions_down

# Cached loading helpers

@st.cache_resource
def load_bundle(path: str):
    return joblib.load(path)

@st.cache_resource
def load_spacy():
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' is not installed. "
            "Run: python -m spacy download en_core_web_sm"
        )
    if "sentencizer" not in nlp.pipe_names:
        nlp.add_pipe("sentencizer")
    return nlp

@st.cache_resource
def load_sbert(model_name: str):
    return SentenceTransformer(model_name)

@st.cache_resource
def load_surprisal_models():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("distilgpt2")
    lm = AutoModelForCausalLM.from_pretrained("distilgpt2")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm.to(device)
    lm.eval()
    return tok, lm, device

# Build full feature vector

def build_feature_matrix(text, bundle):
    nlp = load_spacy()
    feature_cols = bundle["feature_cols"]
    use_surprisal = ("mean_surprisal" in feature_cols)

    tok = lm = device = None
    if use_surprisal:
        tok, lm, device = load_surprisal_models()

    x_num, cleaned = build_numeric_feature_vector(
        text, nlp, feature_cols, use_surprisal, tok, lm, device or "cpu"
    )

    embed_model_name = bundle["embed_model"]
    sbert = load_sbert(embed_model_name)
    emb = sbert.encode(
        [cleaned],
        batch_size=1,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    emb_p = bundle["pca"].transform(emb)

    X_full = np.hstack([x_num.reshape(1, -1), emb_p])
    return X_full, cleaned


st.markdown(
    """
<div style="text-align:center; padding-bottom: 1rem;">
    <h1 style="font-size: 2.4rem; font-weight: 650; margin-bottom: 0.2rem;">
        Cognitive Complexity Estimator
    </h1>
    <p style="font-size: 1.15rem; color: #6e6e73;">
        A clean, minimal interface for analyzing linguistic and cognitive complexity.
    </p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("<h2 style='font-weight:600;'>Settings</h2>", unsafe_allow_html=True)
    model_path = st.text_input("Model file path", "cogload_xgb_hybrid.joblib")
    demo = st.selectbox(
        "Example text",
        [
            "The sun was warm, and the children played in the park.",
            "Many students prefer studying in groups because discussing ideas improves understanding.",
            "Rapid advancements in artificial intelligence have transformed modern decision-making systems.",
        ],
    )

left, right = st.columns([2, 1], gap="large")

with right:
    st.markdown("<h3 style='font-weight:600;'>Model Information</h3>", unsafe_allow_html=True)
    try:
        bundle = load_bundle(model_path)
        st.success("Model loaded successfully.")
        st.caption(
            f"Feature space: {bundle.get('feature_space', 'numeric + PCA(emb)')}<br>"
            f"Embedding model: {bundle.get('embed_model', '')}",
            unsafe_allow_html=True,
        )
    except Exception as e:
        st.error(f"Could not load model: {e}")
        st.stop()

with left:
    st.markdown("<h3 style='font-weight:600;'>Input Text</h3>", unsafe_allow_html=True)
    mode = st.radio("Input mode", ["Paste text", "Upload file"], horizontal=True)

    if mode == "Paste text":
        text = st.text_area("Enter text", value=demo, height=220)
    else:
        file = st.file_uploader("Upload a .txt file", type=["txt"])
        text = file.read().decode("utf-8") if file else ""

    run_btn = st.button("Analyze", type="primary", use_container_width=True)

if run_btn and text.strip():
    with st.spinner("Processing text..."):
        X_full, cleaned = build_feature_matrix(text, bundle)
        model = bundle["model"]
        y_pred = model.predict(X_full)[0]

    st.markdown("<h3 style='font-weight:600;'>Predicted Scores</h3>", unsafe_allow_html=True)

    results = pd.DataFrame(
        {"Metric": TARGET_COLS, "Value": np.round(y_pred, 3)}
    )
    st.table(results)

    level, explanation_md, suggestions_up_md, suggestions_down_md = interpret_scores(y_pred)

    st.markdown(f"**Estimated Level:** {level}")

    with st.expander("Score Details"):
        st.markdown(explanation_md)

    with st.expander("How to Increase Complexity"):
        st.markdown(suggestions_up_md)

    with st.expander("How to Reduce Complexity"):
        st.markdown(suggestions_down_md)

    with st.expander("Processed Input Text"):
        st.write(cleaned)

st.caption(
    "Cognitive Complexity Estimator – regression model combining linguistic features and MiniLM embeddings."
)
