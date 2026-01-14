## DimABSA Task 1 System Description – Code & Experiment Walkthrough

This document explains **what we implemented**, **which data we used**, **where everything lives in the repo**, and **how the model/experiments work end‑to‑end**, so you can confidently present it in your meeting.

---

## 1. Problem & Tasks

- **Track**: SemEval‑2026 Task 3, Track A – **Dimensional Aspect-Based Sentiment Analysis (DimABSA)**  
- **Subtask covered**: **Subtask 1 – DimASR (Dimensional Aspect Sentiment Regression)**  
- **Goal**: Given a review and a set of aspects, predict **Valence–Arousal (VA)** scores in \([1.00, 9.00]\) for each aspect.

Example (what model sees / outputs):
- Input JSONL:
  - `Text`: "average to good thai food, but terrible delivery."
  - `Aspect_VA` (train):  
    - Aspect `"thai food"`, VA `"6.75#6.38"`  
    - Aspect `"delivery"`, VA `"2.88#6.62"`
- Output JSONL (pred):
  - `Aspect_VA`: same structure, but VA predicted by the model.

---

## 2. Data, Splits & File Locations

### 2.1 Original training data (official)

These come from the shared task:

- **Base dir**: `task-dataset/track_a/subtask_1/` (or similar, external to `starter_kit/task1/`)
- Per-language files (examples):
  - `eng_restaurant_train_alltasks.jsonl`
  - `eng_laptop_train_alltasks.jsonl`
  - `rus_restaurant_train_alltasks.jsonl`
  - `ukr_restaurant_train_alltasks.jsonl`

Each record contains:
- `ID`, `Text`
- One of: `Aspect_VA`, `Triplet`, or `Quadruplet`  
  - We handle all three formats and always extract **Aspect** + **VA**.

### 2.2 Our processed data (80/20 split)

We created a reproducible 80/20 train–test split using `split_dataset.py`.

- **Script**: `starter_kit/task1/data/split_dataset.py`
- **Output directories**:
  - Train 80%: `starter_kit/task1/data/train_80/`
  - Test 20%:  `starter_kit/task1/data/test_20/`
- Languages & domains we actually use:
  - `eng`: restaurant, laptop
  - `rus`: restaurant
  - `ukr`: restaurant

**Train files (80%)** – location:
- `starter_kit/task1/data/train_80/eng/eng_restaurant_train_alltasks_train_80.jsonl`
- `starter_kit/task1/data/train_80/eng/eng_laptop_train_alltasks_train_80.jsonl`
- `starter_kit/task1/data/train_80/rus/rus_restaurant_train_alltasks_train_80.jsonl`
- `starter_kit/task1/data/train_80/ukr/ukr_restaurant_train_alltasks_train_80.jsonl`

**Test/validation files (20%)** – location:
- `starter_kit/task1/data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl`
- `starter_kit/task1/data/test_20/eng/eng_laptop_train_alltasks_test_20.jsonl`
- `starter_kit/task1/data/test_20/rus/rus_restaurant_train_alltasks_test_20.jsonl`
- `starter_kit/task1/data/test_20/ukr/ukr_restaurant_train_alltasks_test_20.jsonl`

#### 2.2.1 How the split works (for explanation)

In `split_dataset.py`:
- Convert JSONL → DataFrame (`jsonl_to_df`)  
  - Expand each `Aspect_VA` (or `Triplet`/`Quadruplet`) into its own row.
- Group by `ID` and split **IDs**, not rows → preserves full documents.
- Use `train_test_split(test_size=0.2, random_state=42)` for **80/20**.
- Reconstruct JSONL per language/domain and save under `train_80/` and `test_20/`.

You can say: “We **never leak test reviews into train**; splitting is done by ID with a fixed seed 42, so it’s reproducible.”

---

## 3. Model Architecture – Layer‑by‑Layer

### 3.1 Base model

- **Backbone**: `xlm-roberta-base` (multilingual transformer)
  - 12 layers, hidden size 768, 12 heads.
- **Our wrapper**: `VARoBERTaModel` (in both `pretraining/pretrain.py` and `finetuning/finetune.py`).

### 3.2 Input format to the model

For each (Text, Aspect):
- We construct a single string:  
  \[**aspect**\] `[SEP]` \[**full sentence text**\]
- Example:
  - Aspect: `"food"`, Text: `"The food was excellent and service was slow."`
  - Input: `"food [SEP] The food was excellent and service was slow."`

This lets the model **see the aspect explicitly** and the full context.

### 3.3 Forward pass – which layer does what

1. **Tokenization** (HuggingFace `AutoTokenizer`):
   - Converts text to `input_ids` and `attention_mask`
   - Max length: 192 tokens (`CFG.max_len = 192`)

2. **Transformer encoder** (`AutoModel.from_pretrained(xlm-roberta-base)`):
   - Outputs `last_hidden_state` of shape \([batch, seq_len, 768]\)
   - This captures contextual embeddings for each token.

3. **Mean pooling layer**:
   - We compute a masked mean over the sequence dimension:
     - Multiply `last_hidden_state` by `attention_mask`
     - Sum over tokens and divide by number of valid tokens
   - Result: a single **sentence‑level embedding** per (aspect, text) pair: shape \([batch, 768]\)
   - Intuition: captures the **overall emotional state** for that aspect in context.

4. **Feed‑forward + normalization**:
   - Fully connected layer: `Linear(768 → 768)`
   - LayerNorm: stabilize activations
   - Dropout layers:
     - Base dropout: 0.1
     - FC dropout: 0.3
   - Purpose: add non‑linearity and regularization before regression.

5. **Two separate regression heads**:
   - `valence_head: Linear(768 → 1)`
   - `arousal_head: Linear(768 → 1)`
   - They output:
     - `valence ∈ ℝ`, `arousal ∈ ℝ`
   - Optionally clamped (or just constrained by training) to \([1, 9]\), then formatted as `"V#A"` with 2 decimals.

So in your meeting you can say:  
**“We use XLM‑RoBERTa as a multilingual encoder, then a small 2‑layer regression head on top with separate outputs for Valence and Arousal.”**

---

## 4. Loss Function & Metrics – How It Behaves

### 4.1 Training loss – MSE on VA

For each batch:
- Compute predictions: \(\hat{V}, \hat{A}\)
- Compute **MSE** separately:
  - \( \text{MSE}_V = \frac{1}{n} \sum (\hat{V}_i - V_i)^2 \)
  - \( \text{MSE}_A = \frac{1}{n} \sum (\hat{A}_i - A_i)^2 \)
- **Total loss**:
  - \( \text{Loss} = \text{MSE}_V + \text{MSE}_A \)

Implementation:
- `criterion = nn.MSELoss()`
- `loss_v = criterion(pred_valence, valence)`
- `loss_a = criterion(pred_arousal, arousal)`
- `loss = loss_v + loss_a`

This directly optimizes for **accurate regression** of VA values.

### 4.2 Evaluation metric – RMSE (official for Subtask 1)

For evaluation (using `evaluation_script/metrics_subtask_1_2_3.py`):
- Compute RMSE over both V and A according to the official dimensional definition.
- Script also computes:
  - `RMSE_VA`
  - `PCC_V` (Pearson for Valence)
  - `PCC_A` (Pearson for Arousal)

In training logs and JSON results we record:
- Per‑epoch train loss, val loss, RMSE.
- Best RMSE and best epoch.

### 4.3 Behavior we observed

- Loss decreases steadily in early epochs; early stopping prevents overfitting.
- **Pretraining + fine‑tuning (Experiment 3)** consistently beats **direct fine‑tuning (Experiment 1)**.
- Large model (`xlm-roberta-large`) gives **no additional performance gain** vs. base, while using more GPU and time.

Key numbers (Experiment 3, base model):
- English restaurant: RMSE ≈ **0.62**
- Russian restaurant: RMSE ≈ **0.58**
- Ukrainian restaurant: RMSE ≈ **0.60**

---

## 5. Training Pipeline – Step by Step

### 5.1 High‑level stages

1. **Data split (80/20)**  
   Script: `data/split_dataset.py`
2. **Multilingual pretraining**  
   Script: `pretraining/pretrain.py`
3. **Fine‑tuning per language/domain**  
   Script: `finetuning/finetune.py`
4. **Running defined experiments**  
   Script: `run_all_experiments.py`
5. **Optional ensemble experiments**  
   Folder: `ensemble/`

### 5.2 Commands to reproduce everything

You can show these in the meeting as the “one‑command” stories.

#### (a) Full Task 1 pipeline (data split + pretrain + finetune)

Script: `starter_kit/task1/train_model.sh`

```bash
cd starter_kit/task1
source venv/bin/activate
bash train_model.sh
```

This performs:
- 80/20 split into `data/train_80/` and `data/test_20/`
- Multilingual pretraining (eng, rus, ukr)
- Fine‑tuning for each language.

#### (b) Run all experiments (Exp1, Exp2, Exp3)

Script: `starter_kit/task1/run_all_experiments.py`

```bash
cd starter_kit/task1
source venv/bin/activate
python3 run_all_experiments.py --experiments all --languages eng rus ukr --domains restaurant
```

This:
- Optionally runs pretraining (if not already done).
- Runs:
  - **Experiment 1**: Direct fine‑tuning (no pretraining)
  - **Experiment 2**: Pretrained model, no fine‑tuning (inference‑only)
  - **Experiment 3**: Pretrained + fine‑tuned (our best system)
- Collects results into `experiments/experiment_results.csv`.

#### (c) Run ensemble experiments (Exp1 + Exp3)

Folder: `starter_kit/task1/ensemble/`

```bash
cd starter_kit/task1
source venv/bin/activate
cd ensemble
bash run_ensemble.sh
```

This:
- Combines Exp1 and Exp3 predictions with different strategies:
  - Equal average, weighted average, median, best‑model selection.
- Saves ensemble predictions under `ensemble/results/...`.

---

## 6. Experiments & Results – What We Actually Ran

### 6.1 Experiments summary

We defined 3 core experiments (for each language/domain):

1. **Exp1 – Direct Fine‑Tuning**  
   - Model: `xlm-roberta-base`  
   - Train on 80% data directly (no pretraining).  
   - Output dir: `experiments/exp1_direct_finetune/`

2. **Exp2 – VA Pretrained (No Fine‑Tuning)**  
   - Load multilingual VA‑pretrained model, **no further fine‑tuning**.  
   - Mainly for ablation / baseline.  
   - Output dir: `experiments/exp2_va_pretrained/`

3. **Exp3 – VA Pretrained + Fine‑Tuning (Main System)**  
   - Load `va_roberta_multilingual_best.pth`  
   - Fine‑tune on 80% language‑specific data.  
   - Output dir: `experiments/exp3_va_finetuned/`

For each experiment, we:
- Log per‑epoch metrics (JSON + CSV).
- Save best model checkpoint (.pth, **not in git**, but present locally).
- Save predictions in JSONL submission format.

### 6.2 Large model experiments

We repeated Exp1 and Exp3 with:
- Model: `xlm-roberta-large`
- Result: **identical RMSE** to base model:
  - Eng: 1.24 (Exp1), 0.62 (Exp3)
  - Rus: 0.89 (Exp1), 0.58 (Exp3)
  - Ukr: 1.03 (Exp1), 0.60 (Exp3)

Conclusion you can state:
- “The large model doubles parameters and training time but gives **no improvement**, so we keep the base model.”

### 6.3 Ensemble experiments

Ensemble folder: `starter_kit/task1/ensemble/`

- Strategies:
  - Equal average
  - Weighted average (Exp3 favored)
  - Median
  - Best‑model selection
- Input predictions:
  - Best Exp1 and Exp3 prediction files for each language.
- Output:
  - Ensemble predictions per language/domain in `ensemble/results/...`.

Due to some edge cases where `Aspect_VA` is empty, the official evaluation script occasionally throws a Pearson correlation error.  
However, all **ensemble prediction files themselves are valid** and can be used for submission or manual evaluation.

---

## 7. Where to Find Everything (for your meeting)

- **Main Task 1 README** (high‑level & usage):  
  - `starter_kit/task1/README.md`

- **Architecture alignment with task**:  
  - `starter_kit/task1/ARCHITECTURE.md`

- **Result formats & where metrics are saved**:  
  - `starter_kit/task1/RESULTS_FORMAT.md`  
  - `starter_kit/task1/RESULTS_STRUCTURE.md`

- **Experiments overview & final conclusions**:  
  - `starter_kit/task1/COMPLETE_RESULTS.md`  
  - `starter_kit/task1/EXPERIMENT_SUMMARY.md`  
  - `starter_kit/task1/FINAL_RESULTS_SUMMARY.md`  
  - `starter_kit/task1/LARGE_MODEL_RESULTS.md`

- **Ensemble system**:  
  - Code + docs under `starter_kit/task1/ensemble/`

For your presentation, if you only show 2–3 slides, the critical story is:
1. **Data**: Official DimABSA training → 80/20 split stored under `data/train_80` and `data/test_20`.
2. **Model**: XLM‑RoBERTa‑base with a simple VA regression head (mean pooling + FC + 2 heads).
3. **Training**: Two‑stage (multilingual pretraining + language‑specific fine‑tuning), MSE loss, RMSE metric.
4. **Experiments**: Exp1/2/3 + large model + ensemble; best is **Exp3 with base model**.
5. **Results**: RMSE around 0.58–0.62 for our main systems, competitive and stable across languages.

You can refer to this file as your **“System Explanation”** during the meeting.

