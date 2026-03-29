
import os, re, json, pandas as pd
from tqdm import tqdm

os.makedirs("outputs/q3_spellcheck", exist_ok=True)

print("Loading words...")
TRANS_FOLDER = "data/transcriptions"
all_words = set()

if os.path.exists(TRANS_FOLDER):
    json_files = [f for f in os.listdir(TRANS_FOLDER) if f.endswith('.json')]
    for fname in tqdm(json_files):
        try:
            with open(os.path.join(TRANS_FOLDER, fname), encoding='utf-8') as f:
                segments = json.load(f)
            for seg in segments:
                words = re.findall(r'[\u0900-\u097F]+', seg.get('text', ''))
                all_words.update(words)
        except:
            continue
else:
    print("Using demo words")
    all_words = {"हम","आप","पानी","घर","स्कूल","अनूभव","जानकारि","पाहले","बोहोत","कंप्यूटर","इंटरव्यू","प्रोजेक्ट"}

print(f"Total words: {len(all_words)}")

HINDI_DICTIONARY = {
    "हम","आप","घर","पानी","स्कूल","दिन","रात","बहुत","अच्छा",
    "पहले","अनुभव","जानकारी","कंप्यूटर","इंटरव्यू","प्रोजेक्ट"
}

KNOWN_MISSPELLINGS = {
    "अनूभव":"अनुभव","जानकारि":"जानकारी","पाहले":"पहले","बोहोत":"बहुत"
}

def has_invalid_pattern(word):
    matras = "ािीुूेैोौंःँ"
    if word and word[0] in matras: return True
    if "़़" in word: return True
    if len(word) > 20: return True
    return False

def classify_word(word):
    word = word.strip()
    if len(word) <= 2:
        return "correct","high","Short word"
    if word in {"कंप्यूटर","इंटरव्यू","प्रोजेक्ट"}:
        return "correct","high","Loanword"
    if word in HINDI_DICTIONARY:
        return "correct","high","Dictionary"
    if word in KNOWN_MISSPELLINGS:
        return "incorrect","high",f"Should be '{KNOWN_MISSPELLINGS[word]}'"
    if has_invalid_pattern(word):
        return "incorrect","medium","Invalid pattern"
    if re.match(r'^[\u0900-\u097F]+$', word):
        return "correct","low","Unknown"
    return "correct","low","Uncertain"

print("\nClassifying...")
results = []

for word in tqdm(all_words):
    label, conf, reason = classify_word(word)
    results.append({"word":word,"label":label,"confidence":conf,"reason":reason})

df = pd.DataFrame(results)

print("\nSummary:")
print(df['label'].value_counts())
print(df['confidence'].value_counts())

low_conf = df[df['confidence']=="low"]
print(f"\nLow confidence: {len(low_conf)}")

sample = low_conf.sample(min(40,len(low_conf)), random_state=42)
print(sample[['word','label']])

sample.to_csv("outputs/q3_spellcheck/review_sample.csv", index=False)
df.to_csv("outputs/q3_spellcheck/all_words_classified.csv", index=False, encoding='utf-8-sig')

print("\nSaved successfully!")

print("""
Limitations:
- Regional words
- Proper nouns
- Compound words
- New loanwords
""")