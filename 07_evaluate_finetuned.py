import os
import torch
import librosa
import pandas as pd
from tqdm import tqdm
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from jiwer import wer

# Setup
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BASE = "openai/whisper-small"
FT   = "models/whisper-hindi"
CSV  = "data/test_split.csv"

# Check files
if not os.path.exists(CSV):
    print("test_split.csv missing")
    exit()

if not os.path.exists(FT):
    print("Fine-tuned model missing")
    exit()

df = pd.read_csv(CSV)
df = df[df["audio_path"].apply(os.path.exists)].head(20)

# Load models
b_proc = WhisperProcessor.from_pretrained(BASE)
b_model = WhisperForConditionalGeneration.from_pretrained(BASE).to(DEVICE)

ft_proc = WhisperProcessor.from_pretrained(FT)
ft_model = WhisperForConditionalGeneration.from_pretrained(FT).to(DEVICE)

# Hindi forcing
b_model.config.forced_decoder_ids = b_proc.get_decoder_prompt_ids(language="hi", task="transcribe")
ft_model.config.forced_decoder_ids = ft_proc.get_decoder_prompt_ids(language="hi", task="transcribe")

# Transcribe
def transcribe(model, proc, path):
    audio, _ = librosa.load(path, sr=16000)
    inputs = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.to(DEVICE)

    with torch.no_grad():
        ids = model.generate(inputs)

    return proc.batch_decode(ids, skip_special_tokens=True)[0]

# Run
refs, b_out, ft_out = [], [], []

for _, row in tqdm(df.iterrows(), total=len(df)):
    ref = str(row["text"])
    path = row["audio_path"]

    refs.append(ref)
    b_out.append(transcribe(b_model, b_proc, path))
    ft_out.append(transcribe(ft_model, ft_proc, path))

# WER
b_wer = wer(refs, b_out)
ft_wer = wer(refs, ft_out)

print("\n✅ Result")
print("Baseline WER:", round(b_wer*100, 2), "%")
print("Fine-tuned WER:", round(ft_wer*100, 2), "%")
print("Improvement:", round((b_wer-ft_wer)*100, 2), "%")