import os
import pandas as pd
from project_code.utils import compute_features_from_text

# Paths
DATA_DIR = "data"
ARTIFACT_DIR = "artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# Load raw dataset
raw_df = pd.read_csv(os.path.join(DATA_DIR, "news_dataset.csv"))

# Extract columns
titles = raw_df['title'] if 'title' in raw_df.columns else pd.Series(['']*len(raw_df))
texts = raw_df['text'] if 'text' in raw_df.columns else pd.Series(['']*len(raw_df))

# Compute features
features = compute_features_from_text(titles, texts)

# Combine with raw_df
processed_df = raw_df.copy()
processed_df['title_len'] = features['title_len']
processed_df['text_len'] = features['text_len']
processed_df['title_upper_ratio'] = features['title_upper_ratio']

# Save processed DataFrame
processed_df.to_csv(os.path.join(ARTIFACT_DIR, "news_full_preprocessed.csv"), index=False)

print("Preprocessing complete. File saved to artifacts/news_full_preprocessed.csv")
