

import re
import os
import pandas as pd

os.makedirs("outputs/q2_cleanup", exist_ok=True)



# Basic Hindi number mapping
NUM_MAP = {
    "शून्य":0, "एक":1, "दो":2, "तीन":3, "चार":4,
    "पांच":5, "छह":6, "सात":7, "आठ":8, "नौ":9,
    "दस":10, "बीस":20, "तीस":30, "चालीस":40,
    "पचास":50, "सौ":100, "हज़ार":1000
}

# Idioms where numbers should NOT be converted
IDIOMS = ["दो-चार", "एक-दो", "चार-छह", "दो टूक"]

def normalize_numbers(text):
    """Convert Hindi number words to digits (simple version)"""

    if not isinstance(text, str):
        return text

    # Skip if idiom present
    for idiom in IDIOMS:
        if idiom in text:
            return text

    words = text.split()
    result = []

    for word in words:
        result.append(str(NUM_MAP[word]) if word in NUM_MAP else word)

    return " ".join(result)


# -----------------------------
# English Word Detection
# -----------------------------

def detect_english(text):
    """
    Detect Roman-script English words and tag them
    Example: interview → [EN]interview[/EN]
    """

    if not isinstance(text, str):
        return text, []

    words = text.split()
    tagged = []
    found = []

    for word in words:
        # Check if word is English (A-Z only)
        if re.match(r'^[a-zA-Z]+$', word):
            tagged.append(f"[EN]{word}[/EN]")
            found.append(word)
        else:
            tagged.append(word)

    return " ".join(tagged), found


file_path = "outputs/baseline_results_own.csv"

if not os.path.exists(file_path):
    print(" Run 05_baseline_wer.py first")
    exit()

df = pd.read_csv(file_path)

df["clean_text"] = ""

for i, row in df.iterrows():
    text = str(row.get("hypothesis", ""))

    # Step 1: Normalize numbers
    text = normalize_numbers(text)

    # Step 2: Detect English words
    text, _ = detect_english(text)

    df.at[i, "clean_text"] = text

# Save cleaned output
df.to_csv("outputs/q2_cleanup/cleaned_output.csv", index=False)

print(" Cleaned output saved at: outputs/q2_cleanup/cleaned_output.csv")