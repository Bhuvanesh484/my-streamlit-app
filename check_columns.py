import pandas as pd

# Load your preprocessed CSV
csv_path = r"C:\Users\abhuv\Downloads\TruthShield_Project\artifacts\news_full_preprocessed.csv"
df = pd.read_csv(csv_path)

# Print all column names
print("Columns in your CSV are:", df.columns)
