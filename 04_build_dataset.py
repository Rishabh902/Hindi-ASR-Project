import os
import pandas as pd
from datasets import Dataset, DatasetDict, Audio
from sklearn.model_selection import train_test_split

# Load data
path = "data/processed_dataset.csv"

if not os.path.exists(path):
    print(" File not found")
    exit()

df = pd.read_csv(path)

# Clean data
df = df.dropna(subset=["audio_path", "text"])
df = df[df["text"].str.strip() != ""]

if len(df) < 10:
    print(" Not enough data")
    exit()

# Split
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

# Convert
def to_hf(df):
    ds = Dataset.from_dict({
        "audio": df["audio_path"].tolist(),
        "text": df["text"].tolist()
    })
    return ds.cast_column("audio", Audio(sampling_rate=16000, decode=False))

dataset = DatasetDict({
    "train": to_hf(train_df),
    "validation": to_hf(val_df),
    "test": to_hf(test_df)
})

# Save
dataset.save_to_disk("data/hf_dataset")

print("Done without errors")