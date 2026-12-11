# Detecting AI-Generated Text

This repository contains a final project focused on detecting AI-generated text. The project is notebook-driven and split between:

- **Local notebooks** for data preparation and a classical baseline
- **Google Colab notebooks** for transformer fine-tuning and zero-shot evaluation

## Repository Structure

```text
final_project/
├── data/
├── synthetic_data/
│   ├── claude.csv
│   ├── gemini.csv
│   └── gpt.csv
├── preprocess.ipynb
├── combine.ipynb
├── tf-idf.ipynb
├── train.ipynb
├── unseen_models_test.ipynb
├── Zero_Shot_Test.ipynb
├── Detecting AI Generated Text using Fine Tuning Final Presentation.pptx
├── Final Project Paper.docx
└── final_presentation_recording.mp4
```

## Project Layout

### Notebooks
- `preprocess.ipynb`
- `combine.ipynb`
- `tf-idf.ipynb`
- `train.ipynb`
- `unseen_models_test.ipynb`
- `Zero_Shot_Test.ipynb`

### Data folders
- `synthetic_data/` — synthetic AI-generated text samples:
  - `gpt.csv`
  - `claude.csv`
  - `gemini.csv`
- `data/` — generated parquet artifacts written by the preprocessing/combination notebooks

## Prerequisites

This project has two execution environments:

### 1. Local execution
Use local Jupyter for:
- `preprocess.ipynb`
- `combine.ipynb`
- `tf-idf.ipynb`

These notebooks use a local `.venv` kernel and install some dependencies inline with `pip`.

### 2. Google Colab execution
Use Google Colab for:
- `train.ipynb`
- `unseen_models_test.ipynb`
- `Zero_Shot_Test.ipynb`

These notebooks are configured around Google Drive paths under:

```text
/content/drive/MyDrive/ai_detector/
```

Some of these notebooks assume a GPU-backed Colab runtime for practical execution.

## Local Setup

Create and activate a virtual environment, then install Jupyter.

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install jupyter ipykernel
```

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install jupyter ipykernel
```

Start Jupyter:

```bash
jupyter notebook
```

Then open and run the local notebooks from the repository root.

> Note: The notebooks install some dependencies inline with `pip`, so the full environment is not captured in a single requirements file.

## Google Colab Setup

Use Google Colab for the model training and evaluation notebooks.

### Before running Colab notebooks
1. Mount Google Drive in Colab when prompted by the notebook.
2. Create or use this Drive folder structure:

```text
/content/drive/MyDrive/ai_detector/
├── training_data/
└── sequence1/
```

3. Copy the generated parquet files from this repository’s local `data/` folder into:

```text
/content/drive/MyDrive/ai_detector/training_data/
```

At minimum, the Colab notebooks expect:
- `train.parquet`
- `val.parquet`
- `test.parquet`
- `combined.parquet`

These files must be in:

```text
/content/drive/MyDrive/ai_detector/training_data/
```

before running:
- `train.ipynb`
- `unseen_models_test.ipynb`
- `Zero_Shot_Test.ipynb`

## Recommended Workflow

Run the project in this order:

1. **Run `preprocess.ipynb` locally**
   - Downloads the `Majkel1337/Detect-AI` dataset from Hugging Face using `snapshot_download`
   - Filters text
   - Builds balanced datasets
   - Writes parquet outputs into `data/`

2. **Run `combine.ipynb` locally**
   - Reads `synthetic_data/*.csv`
   - Reads `data/extra_human.parquet`
   - Writes `data/combined.parquet`

3. **Run `tf-idf.ipynb` locally**
   - Loads:
     - `data/train.parquet`
     - `data/val.parquet`
     - `data/test.parquet`
     - `data/combined.parquet`
   - Trains and evaluates a TF-IDF + Logistic Regression baseline

4. **Copy parquet files to Google Drive**
   - Copy `data/*.parquet` into:
     - `/content/drive/MyDrive/ai_detector/training_data/`

5. **Run `train.ipynb` in Google Colab**
   - Fine-tunes a sequence classifier using `distilroberta-base`
   - Saves checkpoints and final model artifacts to Google Drive

6. **Run `unseen_models_test.ipynb` in Google Colab**
   - Loads the saved fine-tuned model
   - Evaluates it on `combined.parquet`

7. **Run `Zero_Shot_Test.ipynb` in Google Colab**
   - Evaluates zero-shot scoring on validation/test data using Qwen models

## What Each Notebook Does

### `preprocess.ipynb`
Prepares the main training, validation, and test data.

It:
- Downloads the `Majkel1337/Detect-AI` dataset from Hugging Face with `snapshot_download`
- Filters text
- Builds balanced data splits
- Writes:
  - `data/train.parquet`
  - `data/val.parquet`
  - `data/test.parquet`
  - `data/extra_human.parquet`

### `combine.ipynb`
Builds an evaluation dataset that combines synthetic model outputs with human text.

It:
- Reads:
  - `synthetic_data/gpt.csv`
  - `synthetic_data/claude.csv`
  - `synthetic_data/gemini.csv`
  - `data/extra_human.parquet`
- Writes:
  - `data/combined.parquet`

### `tf-idf.ipynb`
Trains and evaluates a classical baseline.

It:
- Loads:
  - `data/train.parquet`
  - `data/val.parquet`
  - `data/test.parquet`
  - `data/combined.parquet`
- Trains/evaluates a **TF-IDF + Logistic Regression** classifier

### `train.ipynb`
Configured for **Google Colab** and fine-tunes a transformer sequence classifier.

It:
- Mounts Google Drive
- Uses:
  - `MODEL_NAME = "distilroberta-base"`
- Expects parquet data under:
  - `/content/drive/MyDrive/ai_detector/training_data/`
- Writes checkpoints to:
  - `/content/drive/MyDrive/ai_detector/sequence1/checkpoints`
- Saves the final model/tokenizer to:
  - `/content/drive/MyDrive/ai_detector/sequence1/model`

### `unseen_models_test.ipynb`
Evaluates the saved fine-tuned model on held-out synthetic sources.

It:
- Loads the saved model from:
  - `/content/drive/MyDrive/ai_detector/sequence1/model`
- Evaluates on:
  - `/content/drive/MyDrive/ai_detector/training_data/combined.parquet`

### `Zero_Shot_Test.ipynb`
Configured for **Google Colab/GPU** and performs zero-shot evaluation.

It:
- Mounts Google Drive
- Loads:
  - `/content/drive/MyDrive/ai_detector/training_data/val.parquet`
  - `/content/drive/MyDrive/ai_detector/training_data/test.parquet`
- Evaluates zero-shot scoring using:
  - `Qwen/Qwen2.5-1.5B`
  - `Qwen/Qwen2.5-1.5B-Instruct`

## Outputs and Artifacts

### Local data artifacts
Generated by `preprocess.ipynb`:
- `data/train.parquet`
- `data/val.parquet`
- `data/test.parquet`
- `data/extra_human.parquet`

Generated by `combine.ipynb`:
- `data/combined.parquet`

### Colab training artifacts
Generated by `train.ipynb`:
- Checkpoints:
  - `/content/drive/MyDrive/ai_detector/sequence1/checkpoints`
- Final model/tokenizer:
  - `/content/drive/MyDrive/ai_detector/sequence1/model`

### Input synthetic datasets
Stored in:
- `synthetic_data/gpt.csv`
- `synthetic_data/claude.csv`
- `synthetic_data/gemini.csv`

## Notes and Caveats

- This repository is **not** organized around a single script or CLI entrypoint; the workflow is notebook-based.
- Some notebooks assume **GPU availability**, especially the Colab-based training and zero-shot evaluation workflows.
- Colab-specific paths such as `/content/drive/MyDrive/ai_detector/...` will need to be updated if you run those notebooks in a different environment.
- `preprocess.ipynb` requires **internet access** to download the Hugging Face dataset.
- Local notebooks use a `.venv` kernel and install some dependencies inline, so environment setup is partially notebook-managed.
- The `data/` directory may be empty until the preprocessing notebooks are run.
