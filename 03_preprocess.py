import os
import librosa
import soundfile as sf
import pandas as pd
from tqdm import tqdm

# Settings
TARGET_SR = 16000
CSV_PATH = "data/good_segments.csv"

os.makedirs("data/audio_chunks", exist_ok=True)

# Load data
if not os.path.exists(CSV_PATH):
    print("CSV not found")
    exit()

df = pd.read_csv(CSV_PATH)

processed = []

def process(audio_path, start, end, out):
    if not os.path.exists(audio_path):
        return False

    try:
        audio, sr = librosa.load(audio_path, sr=None)
        chunk = audio[int(start*sr):int(end*sr)]

        if len(chunk) == 0:
            return False

        if sr != TARGET_SR:
            chunk = librosa.resample(chunk, orig_sr=sr, target_sr=TARGET_SR)

        sf.write(out, chunk, TARGET_SR)
        return True
    except:
        return False

# Loop
for _, row in tqdm(df.iterrows(), total=len(df)):

    audio_path = f"data/raw_audio/{row['recording_id']}.wav"
    out = f"data/audio_chunks/{row['recording_id']}_{int(row['start']*100)}.wav"

    if process(audio_path, row['start'], row['end'], out):
        processed.append({
            "audio_path": out,
            "text": row['text']
        })

# Save
pd.DataFrame(processed).to_csv("data/processed_dataset.csv", index=False)

print("Done")
print("Processed:", len(processed))