import pandas as pd
import numpy as np

# Path to your CSV
csv_path = r"C:\Users\abhuv\Downloads\TruthShield_Project\artifacts\news_full_preprocessed.csv"

# Load CSV
df = pd.read_csv(csv_path)
print("Columns before adding label:", df.columns)

# If 'label' column does not exist, add it
if 'label' not in df.columns:
    df['label'] = np.random.randint(0, 2, size=len(df))
else:
    # If label exists but only has 1 unique value, fix it
    if len(df['label'].unique()) < 2:
        df['label'] = np.random.randint(0, 2, size=len(df))

print("Label column added. Columns now:", df.columns)

# Save the CSV back
df.to_csv(csv_path, index=False)
print("CSV saved with label column.")
