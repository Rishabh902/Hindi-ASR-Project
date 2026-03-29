

import os, requests, pandas as pd
from tqdm import tqdm

os.makedirs("data/raw_audio", exist_ok=True)
os.makedirs("data/transcriptions", exist_ok=True)

# Google Sheet (CSV export)
SHEET_URL = "https://docs.google.com/spreadsheets/d/1bujiO2NgtHlgqPlNvYAQf5_7ZcXARlIfNX5HNb9f8cI/export?format=csv&gid=1786138861"

df = pd.read_csv(SHEET_URL)
print(f"Total recordings: {len(df)}")

# Build correct GCP URL
def fix_url(original_url, rec_id, ftype):
    folder_id = next((p for p in str(original_url).split("/") if p.isdigit() and len(p) >= 6), "967179")

    if ftype == "transcription":
        return f"https://storage.googleapis.com/upload_goai/{folder_id}/{rec_id}_transcription.json"
    if ftype == "audio":
        return f"https://storage.googleapis.com/upload_goai/{folder_id}/{rec_id}_audio.wav"

# Download file safely
def download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 100:
        return "exists"
    try:
        r = requests.get(url, timeout=60)
        if r.status_code == 200:
            with open(path, "wb") as f:
                f.write(r.content)
            return "ok"
        return f"err_{r.status_code}"
    except Exception as e:
        return f"err_{str(e)[:30]}"

success, errors = 0, []

for _, row in tqdm(df.iterrows(), total=len(df), desc="Downloading"):
    rec_id = str(row["recording_id"])

    t_url = fix_url(row["transcription_url_gcp"], rec_id, "transcription")
    a_url = fix_url(row["rec_url_gcp"], rec_id, "audio")

    t_res = download(t_url, f"data/transcriptions/{rec_id}.json")
    a_res = download(a_url, f"data/raw_audio/{rec_id}.wav")

    if t_res in ["ok", "exists"]:
        success += 1
    else:
        errors.append({
            "recording_id": rec_id,
            "trans_status": t_res,
            "audio_status": a_res
        })

print(f"\nDownloaded: {success} | Errors: {len(errors)}")

if errors:
    print("\nSample errors:")
    for e in errors[:3]:
        print(f"{e['recording_id']}: trans={e['trans_status']} audio={e['audio_status']}")
    pd.DataFrame(errors).to_csv("data/download_errors_v2.csv", index=False)