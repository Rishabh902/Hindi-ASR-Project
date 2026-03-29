# Hindi ASR Project — Josh Talks Intern Assignment
# Complete Beginner-Friendly Guide

---

## What does this project do?
This project fine-tunes OpenAI's Whisper model on Hindi speech data,
analyzes errors, builds a text cleanup pipeline, and evaluates
using a lattice-based WER (Word Error Rate) system.

---

## Run files IN THIS ORDER

| File | What it does | Run first? |
|------|-------------|-----------|
| 00_setup.py | Install all libraries | YES, FIRST |
| 01_download_data.py | Download audio + JSON from GCP | 2nd |
| 02_eda.py | Explore and understand data | 3rd |
| 03_preprocess.py | Cut audio into small chunks | 4th |
| 04_build_dataset.py | Build HuggingFace dataset | 5th |
| 05_baseline_wer.py | Test Whisper BEFORE training | 6th |
| 06_finetune.py | Fine-tune Whisper (needs GPU) | 7th |
| 07_evaluate_finetuned.py | Compare before vs after WER | 8th |
| 08_error_analysis.py | Categorize errors (Q1d, Q1e, Q1f) | 9th |
| 09_q2_cleanup_pipeline.py | Number normalization + English tagging | 10th |
| 10_q3_spell_check.py | Classify 1.77L Hindi words | 11th |
| 11_q4_lattice_wer.py | Lattice-based fair WER evaluation | 12th |

---

## Folder structure after running

```
hindi_asr_project/
│
├── data/
│   ├── raw_audio/           downloaded WAV files
│   ├── transcriptions/      downloaded JSON files
│   ├── metadata/            downloaded metadata JSONs
│   ├── audio_chunks/        cut audio segments (16kHz)
│   ├── all_segments.csv     all text segments from JSONs
│   ├── good_segments.csv    filtered clean segments
│   ├── processed_dataset.csv  final audio+text pairs
│   └── hf_dataset/          HuggingFace Dataset folder
│
├── models/
│   └── whisper-hindi-finetuned/   your trained model
│
├── outputs/
│   ├── eda_charts/          all EDA graphs (PNG)
│   ├── baseline_results_own.csv
│   ├── baseline_results_fleurs.csv
│   ├── comparison_own_testset.csv
│   ├── wer_table_final.csv  the WER comparison table
│   ├── error_analysis/      error taxonomy + fixes
│   ├── q2_cleanup/          cleaned ASR outputs
│   ├── q3_spellcheck/       spell check results
│   └── q4_lattice/          lattice WER results
│
├── 00_setup.py
├── 01_download_data.py
├── 02_eda.py
├── 03_preprocess.py
├── 04_build_dataset.py
├── 05_baseline_wer.py
├── 06_finetune.py
├── 07_evaluate_finetuned.py
├── 08_error_analysis.py
├── 09_q2_cleanup_pipeline.py
├── 10_q3_spell_check.py
├── 11_q4_lattice_wer.py
└── README.md
```

---

## Which file answers which question?

| Assignment Question | File |
|--------------------|------|
| Q1a — Preprocessing | 02_eda.py + 03_preprocess.py |
| Q1b — Fine-tune Whisper | 06_finetune.py |
| Q1c — WER table | 05_baseline_wer.py + 07_evaluate_finetuned.py |
| Q1d — 25 error samples | 08_error_analysis.py |
| Q1e — Error taxonomy | 08_error_analysis.py |
| Q1f — Propose fixes | 08_error_analysis.py |
| Q1g — Implement one fix | 08_error_analysis.py (number normalization applied) |
| Q2a — Number normalization | 09_q2_cleanup_pipeline.py |
| Q2b — English word detection | 09_q2_cleanup_pipeline.py |
| Q3 — Spell check 1.77L words | 10_q3_spell_check.py |
| Q4 — Lattice-based WER | 11_q4_lattice_wer.py |

---

## Important tips for beginners

1. USE GOOGLE COLAB for GPU (free)
   → Fine-tuning on CPU takes 10-20x longer
   → Go to: https://colab.research.google.com
   → Runtime → Change runtime type → T4 GPU

2. Run files one at a time
   → Each file depends on the previous one
   → Check that data/... files exist before moving on

3. What is WER?
   → Word Error Rate = how many words the model got wrong
   → WER = 0.0 = perfect (0% errors)
   → WER = 1.0 = completely wrong (100% errors)
   → Lower WER = better model

4. What is fine-tuning?
   → Whisper is already trained on 680,000 hours of audio
   → Fine-tuning = teaching it YOUR specific data
   → Like a teacher who already speaks many languages
      learning to understand YOUR accent specifically

5. If download fails
   → Check your internet connection
   → Check if GCP URLs are still active
   → Re-run 01_download_data.py (it skips already-downloaded files)
