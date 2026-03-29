import os
import torch
import librosa
import pandas as pd
from tqdm import tqdm
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from jiwer import wer

# Setup
MODEL = "openai/whisper-small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CSV = "data/test_split.csv"

# Check file
if not os.path.exists(CSV):
    print(" test_split.csv not found")
    exit()

df = pd.read_csv(CSV)

if len(df) == 0:
    print("CSV is empty")
    exit()

df = df.head(20)

# Load model
processor = WhisperProcessor.from_pretrained(MODEL)
model = WhisperForConditionalGeneration.from_pretrained(MODEL).to(DEVICE)

# Hindi forcing
model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
    language="hi", task="transcribe"
)

refs, hyps = [], []

def transcribe(path):
    audio, _ = librosa.load(path, sr=16000)
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(DEVICE)

    with torch.no_grad():
        ids = model.generate(inputs)

    return processor.batch_decode(ids, skip_special_tokens=True)[0]

# Run
for _, row in tqdm(df.iterrows(), total=len(df)):
    if not os.path.exists(row["audio_path"]):
        continue

    pred = transcribe(row["audio_path"])

    refs.append(str(row["text"]))
    hyps.append(pred)

# Check
if len(refs) == 0:
    print(" No audio processed")
    exit()

# WER
score = wer(refs, hyps) 

print("\n Done")
print("Samples:", len(refs))
print("WER:", round(score * 100, 2), "%")