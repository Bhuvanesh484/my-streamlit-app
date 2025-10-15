"""
train_models.py
- Usage: python train_models.py --data_path data/news_dataset.csv
This script:
- Loads a CSV with columns: 'title', 'text', 'label' (label: 'real' / 'fake' / optionally others)
- Preprocesses text, splits train/test
- Trains TF-IDF + LogisticRegression, RandomForest, and a demo LinearRegression for "truth score"
- Builds Sentence-BERT embeddings for semantic search
- Saves artifacts: vectorizer.pkl, logreg.pkl, rf.pkl, linreg.pkl, sbert_embeddings.npy, titles.npy
"""

import argparse
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import os
import nltk
nltk.download('punkt')
nltk.download('stopwords')
from nltk.corpus import stopwords
STOP = set(stopwords.words('english'))

def simple_clean(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    # basic cleanup
    text = text.replace('\n',' ').strip()
    return text

def create_features(df):
    # demo features for linear reg score
    df['title_len'] = df['title'].fillna('').apply(lambda x: len(x))
    df['text_len'] = df['text'].fillna('').apply(lambda x: len(x))
    # proportion of uppercase words (proxy for clickbait)
    def uppercase_ratio(s):
        if not isinstance(s, str) or len(s.split())==0: return 0
        words = s.split()
        up = sum(1 for w in words if w.isupper())
        return up / len(words)
    df['title_upper_ratio'] = df['title'].fillna('').apply(uppercase_ratio)
    return df

def main(data_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    assert 'title' in df.columns and 'text' in df.columns and 'label' in df.columns, "CSV must have title,text,label"

    # clean
    df['title'] = df['title'].apply(simple_clean)
    df['text'] = df['text'].apply(simple_clean)
    df = create_features(df)

    # create a demo 'truth_score' for LinearRegression training:
    # map labels to numeric for demo: real->1.0, fake->0.0, misleading->0.5 (if present)
    def map_score(l):
        if isinstance(l, str):
            l = l.lower()
            if 'real' in l: return 1.0
            if 'fake' in l: return 0.0
            if 'mislead' in l or 'part' in l: return 0.5
        return 0.5
    df['truth_score'] = df['label'].apply(map_score)

    # train/test split
    X_text = df['text']
    y = df['label']
    X_train_text, X_test_text, y_train, y_test, df_train, df_test = train_test_split(
        X_text, y, df, test_size=0.2, random_state=42, stratify=y)

    # TF-IDF
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
    X_train_tfidf = tfidf.fit_transform(X_train_text)
    X_test_tfidf = tfidf.transform(X_test_text)

    # Logistic Regression
    print("Training LogisticRegression...")
    logreg = LogisticRegression(max_iter=1000, class_weight='balanced')
    logreg.fit(X_train_tfidf, y_train)
    preds = logreg.predict(X_test_tfidf)
    print("Logistic Classification Report:")
    print(classification_report(y_test, preds))
    joblib.dump(logreg, os.path.join(out_dir, 'logreg.pkl'))

    # RandomForest
    print("Training RandomForest...")
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, class_weight='balanced')
    rf.fit(X_train_tfidf, y_train)
    preds_rf = rf.predict(X_test_tfidf)
    print("RandomForest Classification Report:")
    print(classification_report(y_test, preds_rf))
    joblib.dump(rf, os.path.join(out_dir, 'rf.pkl'))

    # Linear Regression demo (truth_score)
    print("Training LinearRegression (demo truth score)...")
    feature_cols = ['title_len','text_len','title_upper_ratio']
    linreg = LinearRegression()
    linreg.fit(df_train[feature_cols], df_train['truth_score'])
    # demo metrics
    pred_score = linreg.predict(df_test[feature_cols])
    joblib.dump(linreg, os.path.join(out_dir, 'linreg.pkl'))

    # Save vectorizer
    joblib.dump(tfidf, os.path.join(out_dir, 'tfidf.pkl'))

    # Create Sentence-BERT embeddings for titles (for semantic search)
    print("Creating Sentence-BERT embeddings for titles...")
    model_name = "all-MiniLM-L6-v2"  # small & fast SBERT
    sbert = SentenceTransformer(model_name)
    titles = df['title'].fillna('').tolist()
    batch_size = 256
    embeddings = sbert.encode(titles, batch_size=batch_size, show_progress_bar=True)
    np.save(os.path.join(out_dir, 'sbert_embeddings.npy'), embeddings)
    np.save(os.path.join(out_dir, 'titles.npy'), np.array(titles, dtype=object))
    # Save sample dataframe for lookup
    df.to_csv(os.path.join(out_dir, 'news_full_preprocessed.csv'), index=False)

    print("All artifacts saved to", out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--out_dir", default="artifacts")
    args = parser.parse_args()
    main(args.data_path, args.out_dir)
