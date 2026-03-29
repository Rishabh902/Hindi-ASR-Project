
#Lattice-based WER (fair evaluation)

import os
import pandas as pd
from jiwer import wer
from collections import Counter

os.makedirs("outputs/q4_lattice", exist_ok=True)

print("Running Lattice WER...")

# Sample data (5 model outputs per utterance)
sample_utterances = [
    {
        "id": "utt_001",
        "reference": "अब काफी अच्छा होता है क्योंकि उनकी जनसंख्या बहुत कम है",
        "models": {
            "model_A": "अब काफी अच्छा होता है क्योंकि उनकी जनसंख्या बहुत कम है",
            "model_B": "अब काफी अच्छा होता है क्योंकि उनकी आबादी बहुत कम है",
            "model_C": "अब काफी अच्छा होता क्योंकि उनकी जनसंख्या बहुत कम है",
            "model_D": "अब काफी अच्छा होता है क्योंकि उनकी जनसँख्या बहुत कम है",
            "model_E": "अब काफी अच्छा होता है क्योंकि जनसंख्या बहुत कम है",
        }
    },
    {
        "id": "utt_002",
        "reference": "उसने चौदह किताबें खरीदीं",
        "models": {
            "model_A": "उसने चौदह किताबें खरीदीं",
            "model_B": "उसने 14 किताबें खरीदीं",
            "model_C": "उसने चौदह पुस्तकें खरीदीं",
            "model_D": "उसने चौदह किताबे खरीदी",
            "model_E": "उसने चौदाह किताबें खरीदीं",
        }
    },
    {
        "id": "utt_003",
        "reference": "हम वहाँ गया थे कुड़रमा घाटी तरफ",
        "models": {
            "model_A": "हम वहाँ गए थे कुड़रमा घाटी तरफ",
            "model_B": "हम वहाँ गया था कुड़रमा घाटी तरफ",
            "model_C": "हम वहां गया थे कुड़रमा घाटी की तरफ",
            "model_D": "हम वहाँ गया थे कुडरमा घाटी तरफ",
            "model_E": "हम वहाँ गया थे कुड़रमा घाटी की ओर",
        }
    }
]

# Valid alternatives (numbers, synonyms, spelling)
VALID_ALTERNATIVES = {
    "चौदह": ["14", "१४"],
    "जनसंख्या": ["जनसँख्या", "आबादी"],
    "किताबें": ["किताबे", "पुस्तकें"],
    "खरीदीं": ["खरीदी"],
    "वहाँ": ["वहां"],
    "गया": ["गए", "गई"],
    "था": ["थे"],
    "तरफ": ["की तरफ", "की ओर"]
}

# Build lattice (word-level alternatives)
def build_lattice(ref, models):
    ref_words = ref.split()
    words_per_pos = [set() for _ in ref_words]

    for out in models.values():
        w = out.split()
        for i in range(min(len(ref_words), len(w))):
            words_per_pos[i].add(w[i])

    lattice = []
    for i, ref_word in enumerate(ref_words):
        options = {ref_word}
        if ref_word in VALID_ALTERNATIVES:
            options.update(VALID_ALTERNATIVES[ref_word])
        options.update(words_per_pos[i])
        lattice.append(list(options))

    return lattice

# WER functions
def standard_wer(ref, hyp):
    try:
        return round(wer([ref], [hyp]), 4)
    except:
        return 1.0

def lattice_wer(hyp, lattice):
    hyp_words = hyp.split()
    errors = 0

    for i in range(len(lattice)):
        if i < len(hyp_words):
            if hyp_words[i] not in lattice[i]:
                errors += 1
        else:
            errors += 1

    if len(hyp_words) > len(lattice):
        errors += len(hyp_words) - len(lattice)

    return round(errors / len(lattice), 4)

# Evaluate models
results = []

for utt in sample_utterances:
    lattice = build_lattice(utt["reference"], utt["models"])
    print(f"\n{utt['id']} → {utt['reference']}")

    for name, output in utt["models"].items():
        std = standard_wer(utt["reference"], output)
        lat = lattice_wer(output, lattice)

        print(f"{name}: std={std:.2f}, lat={lat:.2f}")

        results.append({
            "utt": utt["id"],
            "model": name,
            "std_wer": std,
            "lat_wer": lat,
            "improvement": round(std - lat, 4),
            "unfair": std > lat
        })

# Summary (numeric only)
df = pd.DataFrame(results)

summary = df.groupby("model")[["std_wer", "lat_wer", "improvement"]].mean().round(4)
summary["unfair_cases"] = df.groupby("model")["unfair"].sum()

print("\nSummary:")
print(summary)

# Save outputs
df.to_csv("outputs/q4_lattice/detailed.csv", index=False)
summary.to_csv("outputs/q4_lattice/summary.csv")

print("\nSaved results!")

# Model agreement check
def check_agreement(utt, threshold=4):
    ref_words = utt["reference"].split()
    n_models = len(utt["models"])

    for i, ref_word in enumerate(ref_words):
        words = []
        for out in utt["models"].values():
            w = out.split()
            if i < len(w):
                words.append(w[i])

        if words:
            word, count = Counter(words).most_common(1)[0]
            if count >= threshold and word != ref_word:
                print(f"Pos {i}: ref='{ref_word}', models='{word}' ({count}/{n_models})")

print("\nAgreement check:")
for utt in sample_utterances:
    print(f"\n{utt['id']}")
    check_agreement(utt)

print("\nDone!")