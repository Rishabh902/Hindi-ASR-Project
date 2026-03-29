import os
import torch
import librosa
import pandas as pd
from tqdm import tqdm
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from torch.optim import AdamW
from jiwer import wer

# Settings
MODEL = "openai/whisper-small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

train_df = pd.read_csv("data/train_split.csv").dropna()
val_df   = pd.read_csv("data/val_split.csv").dropna()

train_df = train_df[train_df["audio_path"].apply(os.path.exists)].head(100)
val_df   = val_df[val_df["audio_path"].apply(os.path.exists)].head(20)

# Load model
processor = WhisperProcessor.from_pretrained(MODEL, language="Hindi", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(MODEL).to(DEVICE)

model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="hi", task="transcribe")

optimizer = AdamW(model.parameters(), lr=1e-5)

# Helper
def load_sample(path, text):
    try:
        audio, _ = librosa.load(path, sr=16000)
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(DEVICE)

        with processor.as_target_processor():
            labels = processor.tokenizer(text, return_tensors="pt").input_ids.to(DEVICE)

        return inputs, labels
    except:
        return None

# Validation
def eval_wer(df):
    model.eval()
    refs, hyps = [], []

    with torch.no_grad():
        for _, row in df.iterrows():
            try:
                audio, _ = librosa.load(row["audio_path"], sr=16000)
                inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(DEVICE)
                ids = model.generate(inputs)
                pred = processor.batch_decode(ids, skip_special_tokens=True)[0]

                refs.append(row["text"])
                hyps.append(pred)
            except:
                continue

    return wer(refs, hyps) if refs else 1.0

# Training
for epoch in range(3):
    print(f"\nEpoch {epoch+1}")
    model.train()

    for _, row in tqdm(train_df.iterrows(), total=len(train_df)):
        sample = load_sample(row["audio_path"], str(row["text"]))
        if sample is None:
            continue

        inputs, labels = sample

        optimizer.zero_grad()
        out = model(input_features=inputs, labels=labels)
        loss = out.loss

        loss.backward()
        optimizer.step()

    val_score = eval_wer(val_df)
    print(f"Val WER: {round(val_score*100,2)}%")

# Save
model.save_pretrained("models/whisper-hindi")
processor.save_pretrained("models/whisper-hindi")

print("Training Done") 

