"""
app.py - Streamlit UI for TruthShield
Run: streamlit run app.py
"""

import streamlit as st
from project_code.utils import predict_all_models, explain_logistic, semantic_search, load_df, compute_features_from_text
from project_code.train_models import main as train_model
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import os

st.set_page_config(page_title="TruthShield", page_icon="🛡️", layout="wide")

# Custom CSS / simple theme
st.markdown("""
<style>
body { background: #f5f5f5; }
header[data-testid="stHeader"] { background: linear-gradient(90deg,#0f172a,#0b3d91); }
.main > div { padding: 1rem 2rem; }
.reportview-container .markdown-text-container { font-family: "Helvetica", "Arial", sans-serif; }
.card { background: white; padding: 1rem; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
.small-muted { color: #6b7280; font-size: 12px; }
</style>
""", unsafe_allow_html=True)

st.title("🛡️ TruthShield — AI-Powered Fake News & Misinformation Detector")
st.write("Paste a news title or article text, or search from preloaded dataset.")

# Sidebar for model selection
with st.sidebar:
    st.header("Settings")
    model_choice = st.selectbox("Preferred model (inference)", ["LogisticRegression", "RandomForest"])
    show_explain = st.checkbox("Show explanation (Logistic)", value=True)
    top_k_sim = st.slider("Semantic search results", min_value=1, max_value=10, value=5)

# Load dataset info
df = load_df()

# Map numeric labels to human-readable strings
label_map = {0: "FAKE", 1: "REAL"}  # adjust if your dataset uses different numeric labels

col1, col2 = st.columns([2, 1])

with col1:
    user_title = st.text_input("Enter article title (or paste text):", "")
    user_text_expand = st.checkbox("Paste full article text (optional)", value=False)
    user_text = ""
    if user_text_expand:
        user_text = st.text_area("Article text (optional):", height=200)

    check_btn = st.button("Check News")

    if check_btn and user_title.strip() == "" and user_text.strip() == "":
        st.warning("Please enter a title or text.")
    elif check_btn:
        # 1) Search dataset for exact match
        matched_rows = df[df['title'].str.lower() == user_title.strip().lower()] if user_title else pd.DataFrame()
        if not matched_rows.empty:
            row = matched_rows.iloc[0]
            found_text = row['text']
            st.markdown("**Found in dataset — using stored article text for prediction**")
            text_to_pred = found_text
            source_info = row.get('source', '') if 'source' in row else ''
        else:
            st.markdown("**Not found exact. Performing semantic search for similar headlines...**")
            sims = semantic_search(user_title if user_title else user_text, top_k=top_k_sim)
            sim_df = pd.DataFrame(sims)
            st.table(sim_df[['title','score']])
            # use user's text if provided else top similar title's text from dataset
            if user_text.strip() != "":
                text_to_pred = user_text
            else:
                emb_top_idx = sims[0]['index']
                row = df.iloc[emb_top_idx]
                text_to_pred = row['text']

        # Compute features
        features = compute_features_from_text(user_title, text_to_pred)

        # Predict using all models
        logistic_prob, rf_prob, linear_score = predict_all_models(text_to_pred, features_dict=features)

        st.markdown("### Prediction Summary")
        cols = st.columns(3)
        with cols[0]:
            st.subheader("Logistic Regression")
            if logistic_prob:
                # get top label safely
                top_label = max(logistic_prob, key=logistic_prob.get)
                # map numeric to string if needed
                if isinstance(top_label, (int, np.integer)):
                    top_label_str = label_map.get(top_label, str(top_label))
                else:
                    top_label_str = str(top_label)
                st.write(f"**{top_label_str.upper()}**  — confidence {logistic_prob[top_label]:.2f}")
                st.write(logistic_prob)
            else:
                st.write("Model not loaded")

        with cols[1]:
            st.subheader("Random Forest")
            if rf_prob:
                top_label_rf = max(rf_prob, key=rf_prob.get)
                # map numeric to string
                if isinstance(top_label_rf, (int, np.integer)):
                    top_label_rf_str = label_map.get(top_label_rf, str(top_label_rf))
                else:
                    top_label_rf_str = str(top_label_rf)
                st.write(f"**{top_label_rf_str.upper()}**  — confidence {rf_prob[top_label_rf]:.2f}")
                st.write(rf_prob)
            else:
                st.write("Model not loaded")

        with cols[2]:
            st.subheader("Linear Score (Demo)")
            st.write(f"Predicted truth score (0-1): **{linear_score:.3f}**")
            st.caption("Linear regression is used here as an illustrative continuous score.")

        # Explanation
        if show_explain:
            st.markdown("---")
            st.markdown("### Explanation (Logistic)")
            cls, conf, words = explain_logistic(text_to_pred, top_k=10)
            if isinstance(cls, (int, np.integer)):
                cls_str = label_map.get(cls, str(cls))
            else:
                cls_str = str(cls)
            st.write(f"Top predicted class: **{cls_str}** (confidence {conf:.2f})")
            if words:
                explain_df = pd.DataFrame(words, columns=["word","contrib_score"])
                st.table(explain_df)

        # Charts
        st.markdown("---")
        st.markdown("### Quick Visuals")
        probs = logistic_prob if logistic_prob else {}
        if probs:
            items = []
            for k,v in probs.items():
                k_str = label_map.get(k, str(k)) if isinstance(k, (int, np.integer)) else str(k)
                items.append((k_str, v))
            dfp = pd.DataFrame(items, columns=["label","prob"])
            fig = px.pie(dfp, names='label', values='prob', title='Logistic Probabilities')
            st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Dataset Stats")
    st.write(f"Total articles loaded: **{len(df):,}**")
    if 'label' in df.columns:
        counts = df['label'].value_counts().reset_index()
        counts.columns = ['label','count']
        fig2 = px.bar(counts, x='label', y='count', title='Label distribution')
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Bulk Upload & Batch Predict")
    uploaded_file = st.file_uploader("Upload CSV with titles (col name: title)", type=['csv'])
    if uploaded_file is not None:
        upload_df = pd.read_csv(uploaded_file)
        st.write("Uploaded sample:")
        st.dataframe(upload_df.head())
        if st.button("Batch Predict Uploaded Titles"):
            results = []
            for t in upload_df['title'].fillna('').astype(str).tolist():
                sims = semantic_search(t, top_k=1)
                cand_idx = sims[0]['index'] if sims else None
                text_to_pred = df.iloc[cand_idx]['text'] if cand_idx is not None else t
                features = compute_features_from_text(t, text_to_pred)
                logistic_prob, rf_prob, linear_score = predict_all_models(text_to_pred, features)
                top_label = max(logistic_prob, key=logistic_prob.get) if logistic_prob else 'N/A'
                # map numeric to string safely
                if isinstance(top_label, (int, np.integer)):
                    top_label_str = label_map.get(top_label, str(top_label))
                else:
                    top_label_str = str(top_label)
                results.append({'title': t, 'prediction': top_label_str, 'score': logistic_prob.get(top_label, 0)})
            res_df = pd.DataFrame(results)
            st.write(res_df.head(200))
            st.success("Batch predictions done.")

st.markdown("---")
st.markdown("### Notes")
st.write(
"""
- This is a demo pipeline: best performance requires fine-tuning transformer models on domain-specific datasets.
- You can replace the logistic classifier with a HuggingFace fine-tuned model and update `predict_all_models`.
- For heavy traffic, containerize (Docker) and deploy as a REST API; Streamlit is great for demos and dashboards.
"""
)
