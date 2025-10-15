"""
utils.py - helper functions for loading artifacts, predicting, explaining, and semantic search.
"""

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os

ARTIFACT_DIR = "artifacts"

# cached loads
_tf = None
_logreg = None
_rf = None
_linreg = None
_sbert = None
_embeddings = None
_titles = None
_df = None

def load_tfidf():
    global _tf
    if _tf is None:
        _tf = joblib.load(os.path.join(ARTIFACT_DIR, "tfidf.pkl"))
    return _tf

def load_logreg():
    global _logreg
    if _logreg is None:
        _logreg = joblib.load(os.path.join(ARTIFACT_DIR, "logreg.pkl"))
    return _logreg

def load_rf():
    global _rf
    if _rf is None:
        _rf = joblib.load(os.path.join(ARTIFACT_DIR, "rf.pkl"))
    return _rf

def load_linreg():
    global _linreg
    if _linreg is None:
        _linreg = joblib.load(os.path.join(ARTIFACT_DIR, "linreg.pkl"))
    return _linreg

def load_sbert():
    global _sbert
    if _sbert is None:
        _sbert = SentenceTransformer("all-MiniLM-L6-v2")
    return _sbert

def load_embeddings():
    global _embeddings, _titles
    if _embeddings is None:
        _embeddings = np.load(os.path.join(ARTIFACT_DIR, 'sbert_embeddings.npy'))
        _titles = np.load(os.path.join(ARTIFACT_DIR, 'titles.npy'), allow_pickle=True)
    return _embeddings, _titles

def load_df():
    global _df
    if _df is None:
        _df = pd.read_csv(os.path.join(ARTIFACT_DIR, 'news_full_preprocessed.csv'))
    return _df

def predict_all_models(text, features_dict=None):
    tf = load_tfidf()
    logreg = load_logreg()
    rf = load_rf()
    linreg = load_linreg()

    X = tf.transform([text])
    # logistic probs as mapping
    try:
        labels = logreg.classes_
        probs = logreg.predict_proba(X)[0]
        logistic_prob = dict(zip(labels, probs))
    except Exception:
        logistic_prob = {}

    try:
        labels_rf = rf.classes_
        probs_rf = rf.predict_proba(X)[0]
        rf_prob = dict(zip(labels_rf, probs_rf))
    except Exception:
        rf_prob = {}

    # linear score uses provided features (title_len etc.)
    linear_score = None
    if features_dict is not None:
        feat_order = ['title_len', 'text_len', 'title_upper_ratio']
        x = np.array([features_dict.get(k, 0) for k in feat_order]).reshape(1, -1)
    linear_score = float(linreg.predict(x)[0])

    return logistic_prob, rf_prob, linear_score

def explain_logistic(text, top_k=10):
    tf = load_tfidf()
    logreg = load_logreg()
    X = tf.transform([text])
    proba = logreg.predict_proba(X)[0]
    classes = logreg.classes_
    top_class_idx = int(np.argmax(proba))
    target_class = classes[top_class_idx]
    coef = logreg.coef_[0] if logreg.coef_.shape[0] == 1 else logreg.coef_[top_class_idx]
 # assumes binary or multinomial
    try:
        feat_names = tf.get_feature_names_out()
    except:
        feat_names = tf.get_feature_names()
    x_array = X.toarray()[0]
    contrib = x_array * coef
    top_idx = np.argsort(contrib)[-top_k:][::-1]
    words = [(feat_names[i], float(contrib[i])) for i in top_idx if contrib[i] != 0]
    return target_class, proba[top_class_idx], words

def semantic_search(query, top_k=5):
    sbert = load_sbert()
    embeddings, titles = load_embeddings()
    q_emb = sbert.encode([query])
    sims = cosine_similarity(q_emb, embeddings)[0]
    top_idx = np.argsort(sims)[::-1][:top_k]
    results = [{"title": titles[i], "score": float(sims[i]), "index": int(i)} for i in top_idx]
    return results

# Fixed compute_features_from_text
def compute_features_from_text(title_series, text_series):
    """
    Computes features from title and text series.
    Returns a dict of features with Pandas Series as values.
    """
    f = {}
    # Ensure inputs are Series
    title_series = pd.Series(title_series) if not isinstance(title_series, pd.Series) else title_series
    text_series = pd.Series(text_series) if not isinstance(text_series, pd.Series) else text_series

    f['title_len'] = title_series.apply(lambda x: len(str(x)) if pd.notnull(x) else 0)
    f['text_len'] = text_series.apply(lambda x: len(str(x)) if pd.notnull(x) else 0)
    
    # Title uppercase ratio
    def title_upper_ratio(title):
        if pd.isnull(title) or len(str(title).split()) == 0:
            return 0
        words = str(title).split()
        upper_count = sum(1 for w in words if w.isupper())
        return upper_count / len(words)
    
    f['title_upper_ratio'] = title_series.apply(title_upper_ratio)
    return f
