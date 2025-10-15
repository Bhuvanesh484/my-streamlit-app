import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import os

ARTIFACT_DIR = "artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# Load preprocessed data
df = pd.read_csv(os.path.join(ARTIFACT_DIR, 'news_full_preprocessed.csv'))

# Make sure your dataframe has a 'title' column
titles = df['title'].astype(str).tolist()

# Load SBERT model
sbert = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
embeddings = sbert.encode(titles, show_progress_bar=True)

# Save embeddings and titles
np.save(os.path.join(ARTIFACT_DIR, 'sbert_embeddings.npy'), embeddings)
np.save(os.path.join(ARTIFACT_DIR, 'titles.npy'), np.array(titles, dtype=object))

print("Embeddings generated and saved.")
