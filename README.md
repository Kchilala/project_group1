# Emotion Classification (Lyrics) + Song Recommendations (Prototype)

This repository is a prototype that:

1) predicts an **emotion** from a piece of text (intended for *song lyrics*) using a fine-tuned Transformer model, and  
2) returns a small set of **song recommendations** filtered by that predicted emotion.

It is a course-style / experimental project (not production-ready).

## How it works (high level)

- **Training data**: a CSV of lyrics (or text) + emotion labels.
- **Model**: `FacebookAI/roberta-base` fine-tuned for multi-class text classification.
- **Inference**: given input lyrics, the model predicts a class id → mapped back to an emotion label.
- **Recommendations**: filter a Spotify dataset by that emotion and rank by `Similarity Score 1`, then sample a few songs.

## Repository layout

- `preprocessing.py`: creates the cleaned/stratified training dataset and exports label encoders.
- `model.py`: fine-tunes RoBERTa and saves the model/tokenizer to `spotify_model_final/`.
- `gui.py`: Tkinter GUI to paste lyrics → predict emotion → show recommendations.
- `small_test.py`: CLI test that runs a single prediction + prints recommendations.
- `recommendations.py`: helper function to select recommendation candidates.
- `analysis.py`: quick dataset stats (currently uses hard-coded local paths).
- `label_encoder.pkl`: maps raw emotion strings → numeric ids (first encoding step).
- `label_encoder_after_proprocessing.pkl`: maps filtered/stratified labels → ids (second encoding step).

## Expected files (not committed here)

Several large artifacts are expected to exist next to the scripts:

- `spotify_dataset.csv`: dataset used for recommendation lookups. Must include at least:
  - `emotion` (string label)
  - `Artist(s)`
  - `song`
  - `Similarity Score 1` (numeric)
- `cleaned_dataset_spotify.csv`: cleaned dataset used for preprocessing/training (must include `text` and `label` columns as used by the scripts).
- `stratified_sample_of_song_labels.csv`: the training sample created by `preprocessing.py`.
- `spotify_model_final/`: saved Hugging Face model + tokenizer created by `model.py`.

## Setup

This project uses Python + Hugging Face Transformers.

1) Create and activate a virtualenv (recommended).
2) Install dependencies from `requirements.txt`.

Note: `requirements.txt` in this repo is UTF-16 encoded; if `pip` complains, convert it to UTF-8 first and retry.

## Usage

### Train the model

1) Make sure `stratified_sample_of_song_labels.csv` exists (created by `preprocessing.py`).
2) Run:

```bash
python model.py
```

This should create `spotify_model_final/`.

### Run the GUI

Ensure `spotify_model_final/`, `spotify_dataset.csv`, and the `label_encoder*.pkl` files exist, then run:

```bash
python gui.py
```

### Run a quick CLI test

```bash
python small_test.py
```

## Known issues / limitations

- `preprocessing.py` and `analysis.py` contain **hard-coded Windows file paths** and will not run as-is on other machines.
- Some file/column naming is inconsistent across scripts (`label` vs `emotion` in recommendation logic).
- The recommendation method is simplistic (filter + sort + random sample).
- No automated tests or reproducible training pipeline are included yet.
