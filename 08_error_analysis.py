import os
import pandas as pd
from jiwer import wer

# File
CSV = "outputs/comparison_own_testset.csv"

if not os.path.exists(CSV):
    print("Comparison file missing")
    exit()

df = pd.read_csv(CSV)

# Filter only errors
df = df[df["finetuned_correct"] == False]

if len(df) == 0:
    print("✅ No errors found")
    exit()

# Take sample
df = df.head(25)

# Simple classification
def classify(ref, hyp):
    ref_words = str(ref).split()
    hyp_words = str(hyp).split()

    if hyp.strip() == "":
        return "Deletion"
    if len(hyp_words) > len(ref_words) * 1.5:
        return "Hallucination"
    if len(hyp_words) < len(ref_words) * 0.5:
        return "Missing Words"
    return "Other"

# Apply
df["error_type"] = df.apply(lambda x: classify(x["reference"], x["finetuned_output"]), axis=1)

# Count
counts = df["error_type"].value_counts()

print("\n📊 Error Types:")
print(counts)

# Show examples
print("\n Sample Errors:\n")
for _, row in df.head(5).iterrows():
    print("REF :", row["reference"])
    print("PRED:", row["finetuned_output"])
    print("TYPE:", row["error_type"])
    print("-"*40)