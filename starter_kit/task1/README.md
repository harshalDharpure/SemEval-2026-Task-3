# DimABSA2026 Task 1: Dimensional Aspect Sentiment Regression

This repository contains the complete implementation for **Subtask 1: Dimensional Aspect Sentiment Regression (DimASR)** of the SemEval-2026 Task 3 (Track A: DimABSA).

## Overview

This research implements a two-stage training pipeline for predicting Valence-Arousal (VA) scores for aspect-based sentiment analysis:

1. **Pretraining Stage**: Train a multilingual VA-RoBERTa model on multiple languages (English, Japanese, Russian, Ukrainian) to learn general VA representations
2. **Fine-tuning Stage**: Fine-tune the pretrained model on English data for specific domains (Restaurant, Laptop)

## Research Methodology

### Approach
- **Base Model**: XLM-RoBERTa-base (multilingual transformer)
- **Loss Function**: Mean Squared Error (MSE) only - no other loss functions
- **Training Strategy**: Two-stage training (pretraining → fine-tuning)
- **Pooling Strategy**: Mean pooling over sequence tokens
- **Regression Heads**: Separate linear heads for Valence and Arousal prediction

### Why This Approach?
1. **Multilingual Pretraining**: Leverages cross-lingual knowledge from multiple languages
2. **Domain-Specific Fine-tuning**: Adapts the general model to specific domains
3. **MSE Loss**: Directly optimizes for regression accuracy without additional complexity
4. **Mean Pooling**: Captures overall sentence semantics for aspect-level prediction

## Data Processing Pipeline

### Dataset Structure

The official training data is organized as follows:
```
original_data/
├── eng/
│   ├── eng_restaurant_train_alltasks.jsonl
│   └── eng_laptop_train_alltasks.jsonl
├── rus/
│   └── rus_restaurant_train_alltasks.jsonl
└── ukr/
    └── ukr_restaurant_train_alltasks.jsonl
```

### Data Splitting (80/20 Split)

**Step 1: Dataset Splitting** (`data/split_dataset.py`)

The original training data is split into:
- **80% Training Set** (`data/train_80/`): Used for model training
- **20% Test Set** (`data/test_20/`): Used for validation and final evaluation

**How it works:**
1. Load JSONL files from the original data directory
2. Convert to DataFrame format (one row per aspect)
3. Group by record ID to maintain document structure
4. Split unique IDs using `train_test_split` with `test_size=0.2` and `random_state=42`
5. Reconstruct JSONL format maintaining original structure
6. Save to `train_80/` and `test_20/` directories

**Code Explanation:**
```python
# Load and convert JSONL to DataFrame
jsonl_data = load_jsonl(input_file)  # Load original data
df = jsonl_to_df(jsonl_data)         # Convert to DataFrame (one row per aspect)

# Split by unique IDs (maintains document structure)
unique_ids = df['ID'].unique()
train_ids, test_ids = train_test_split(
    unique_ids,
    test_size=0.2,      # 20% for testing
    random_state=42     # Reproducibility
)

# Split data and reconstruct JSONL format
train_df = df[df['ID'].isin(train_ids)]
test_df = df[df['ID'].isin(test_ids)]
```

**Result:**
- `data/train_80/`: Contains 80% of the data for training
- `data/test_20/`: Contains 20% of the data for testing/validation

### Data Usage in Training Pipeline

1. **Pretraining Stage**:
   - **Input**: `data/train_80/` (80% split)
   - **Purpose**: Train multilingual model on eng, rus, ukr restaurant data
   - **Further Split**: 90% train / 10% validation (internal split)

2. **Fine-tuning Stage**:
   - **Training Data**: `data/train_80/` (English only)
   - **Test Data**: `data/test_20/` (English only)
   - **Purpose**: Fine-tune pretrained model on English domains
   - **Further Split**: 90% train / 10% validation (internal split)

## Complete Code Explanation

### 1. Dataset Splitting (`data/split_dataset.py`)

**Purpose**: Split official training data into 80/20 train/test sets

**Key Functions:**
- `load_jsonl()`: Loads JSONL files line by line
- `jsonl_to_df()`: Converts JSONL to DataFrame (expands Aspect_VA list)
- `reconstruct_jsonl()`: Reconstructs JSONL format from grouped DataFrame
- `main()`: Orchestrates the splitting process

**Process:**
1. For each language and file:
   - Load JSONL → Convert to DataFrame
   - Group by ID → Split IDs (80/20)
   - Reconstruct JSONL → Save to train_80/ and test_20/

### 2. Pretraining (`pretraining/pretrain.py`)

**Purpose**: Train multilingual VA-RoBERTa model on multiple languages

**Model Architecture (`VARoBERTaModel`):**
```python
class VARoBERTaModel(nn.Module):
    def __init__(self, model_name):
        # Base transformer (XLM-RoBERTa)
        self.model = AutoModel.from_pretrained(model_name)
        
        # Dropout layers
        self.dropout = nn.Dropout(0.1)
        self.fc_dropout = nn.Dropout(0.3)
        
        # Regression architecture
        self.fc = nn.Linear(768, 768)              # Fully connected layer
        self.layer_norm = nn.LayerNorm(768)        # Layer normalization
        self.valence_head = nn.Linear(768, 1)      # Valence regression head
        self.arousal_head = nn.Linear(768, 1)      # Arousal regression head
```

**Forward Pass:**
1. Input: `[aspect] [SEP] [text]` → Tokenized
2. XLM-RoBERTa encoding → Sequence embeddings
3. Mean pooling over sequence (masked)
4. FC layer + LayerNorm + Dropout
5. Separate heads → Valence and Arousal predictions

**Loss Function:**
```python
# MSE Loss for both Valence and Arousal
criterion = nn.MSELoss()

# Forward pass
pred_valence, pred_arousal = model(input_ids, attention_mask)

# Compute losses
loss_v = criterion(pred_valence, valence)      # Valence MSE
loss_a = criterion(pred_arousal, arousal)      # Arousal MSE
loss = loss_v + loss_a                         # Combined loss

# Backward pass
loss.backward()
optimizer.step()
```

**Training Process:**
1. Load data from `data/train_80/` (multiple languages)
2. Process JSONL → Extract (Text, Aspect, Valence, Arousal)
3. Create dataset → Tokenize `[aspect] [SEP] [text]`
4. Train for 5 epochs with MSE loss
5. Save best model based on validation RMSE

### 3. Fine-tuning (`finetuning/finetune.py`)

**Purpose**: Fine-tune pretrained model on English data and generate predictions

**Process:**
1. Load pretrained model from `pretraining/models/`
2. Load English training data from `data/train_80/eng/`
3. Fine-tune on each domain (restaurant, laptop)
4. Use early stopping (patience=3) to prevent overfitting
5. Generate predictions on `data/test_20/eng/`
6. Save predictions to `predictions/`

**Early Stopping:**
```python
if val_rmse < best_rmse:
    best_rmse = val_rmse
    patience_counter = 0
    # Save best model
else:
    patience_counter += 1
    if patience_counter >= 3:  # Early stopping
        break
```

**Prediction Generation:**
1. Load best fine-tuned model
2. Process test data → Generate predictions
3. Format predictions → Reconstruct JSONL with VA scores
4. Save to `predictions/pred_{lang}_{domain}.jsonl`

## Loss Function: Mean Squared Error (MSE)

### Why MSE?

MSE is the standard loss function for regression tasks because:
1. **Direct Optimization**: Minimizes the squared difference between predicted and true values
2. **Differentiable**: Smooth gradient for stable training
3. **Penalizes Large Errors**: Squared term gives more weight to larger errors
4. **Interpretable**: RMSE (root of MSE) is in the same units as the target

### Mathematical Formulation

For Valence:
```
MSE_valence = (1/n) * Σ(pred_valence_i - true_valence_i)²
```

For Arousal:
```
MSE_arousal = (1/n) * Σ(pred_arousal_i - true_arousal_i)²
```

Combined Loss:
```
Loss = MSE_valence + MSE_arousal
```

### Implementation

```python
import torch.nn as nn

# Initialize MSE loss
criterion = nn.MSELoss()

# During training
pred_valence, pred_arousal = model(input_ids, attention_mask)
loss_v = criterion(pred_valence, valence)      # Valence MSE
loss_a = criterion(pred_arousal, arousal)     # Arousal MSE
total_loss = loss_v + loss_a                  # Combined loss

# Backward pass
total_loss.backward()
optimizer.step()
```

### Evaluation Metric: RMSE

Root Mean Squared Error (RMSE) is used for evaluation:
```
RMSE = √(MSE)
```

We compute separate RMSE for Valence and Arousal, then average:
```python
rmse_v = np.sqrt(mean_squared_error(true_valence, pred_valence))
rmse_a = np.sqrt(mean_squared_error(true_arousal, pred_arousal))
rmse = (rmse_v + rmse_a) / 2
```

## Repository Structure

```
task1/
├── pretraining/              # Pretraining code and models
│   ├── pretrain.py          # Pretraining script
│   └── models/              # Pretrained model checkpoints
│       ├── va_roberta_multilingual_best.pth
│       ├── va_roberta_multilingual_final.pth
│       ├── tokenizer.json
│       └── config.json
│
├── finetuning/              # Fine-tuning code and models
│   ├── finetune.py          # Fine-tuning script
│   └── models/              # Fine-tuned model checkpoints
│       ├── va_roberta_eng_restaurant_best.pth
│       └── va_roberta_eng_laptop_best.pth
│
├── data/                    # Data directory
│   ├── split_dataset.py     # Dataset splitting script
│   ├── train_80/           # 80% training split
│   │   ├── eng/
│   │   ├── rus/
│   │   └── ukr/
│   └── test_20/            # 20% test split
│       ├── eng/
│       ├── rus/
│       └── ukr/
│
├── predictions/             # Final prediction files
│   ├── pred_eng_restaurant.jsonl
│   └── pred_eng_laptop.jsonl
│
├── evaluation_script/      # Evaluation metrics
│   ├── metrics_subtask_1_2_3.py  # Evaluation script
│   └── README.md           # Evaluation instructions
│
├── sample_submission_files/ # Sample submission format
│   └── subtask_1/          # Sample files for Subtask 1
│
├── run_pipeline.py          # Main pipeline script
└── README.md               # This file
```

## Requirements

- Python 3.8+
- PyTorch >= 1.9.0
- Transformers >= 4.20.0
- scikit-learn >= 1.0.0
- pandas >= 1.3.0
- tqdm >= 4.60.0
- numpy >= 1.21.0

Install dependencies:
```bash
pip install torch transformers scikit-learn pandas tqdm numpy
```

## Usage

### Quick Start: Complete Pipeline

Run the complete pipeline (data splitting → pretraining → fine-tuning):
```bash
python run_pipeline.py --data_dir /path/to/original/data
```

### Step-by-Step Execution

#### Step 1: Split Dataset (80/20)

Split the official training data into 80% training and 20% test sets:

```bash
python data/split_dataset.py \
    --input_dir /path/to/original/data \
    --output_dir data \
    --languages eng jpn rus ukr \
    --test_size 0.2 \
    --seed 42
```

**Output:**
- `data/train_80/`: 80% of data for training
- `data/test_20/`: 20% of data for testing

#### Step 2: Pretraining

Train multilingual VA-RoBERTa model:

```bash
python pretraining/pretrain.py \
    --data_dir data/train_80 \
    --output_dir pretraining/models \
    --languages eng jpn rus ukr \
    --domains restaurant \
    --model_name xlm-roberta-base
```

**What happens:**
1. Loads training data from `data/train_80/` (eng, jpn, rus, ukr)
2. Splits into 90% train / 10% validation internally
3. Trains for 5 epochs with MSE loss
4. Saves best model based on validation RMSE

**Output:**
- `pretraining/models/va_roberta_multilingual_best.pth`: Best model
- `pretraining/models/va_roberta_multilingual_final.pth`: Final epoch model

#### Step 3: Fine-tuning

Fine-tune pretrained model on English data:

```bash
python finetuning/finetune.py \
    --pretrained_model_dir pretraining/models \
    --data_dir data/train_80 \
    --test_data_dir data/test_20 \
    --output_dir finetuning/models \
    --lang eng \
    --domains restaurant laptop \
    --model_name xlm-roberta-base
```

**What happens:**
1. Loads pretrained model from `pretraining/models/`
2. Fine-tunes on English data from `data/train_80/eng/`
3. Uses `data/test_20/eng/` for validation
4. Applies early stopping (patience=3)
5. Generates predictions on test set

**Output:**
- `finetuning/models/va_roberta_eng_restaurant_best.pth`: Restaurant model
- `finetuning/models/va_roberta_eng_laptop_best.pth`: Laptop model
- `predictions/pred_eng_restaurant.jsonl`: Restaurant predictions
- `predictions/pred_eng_laptop.jsonl`: Laptop predictions

## Model Architecture Details

### Input Processing

1. **Text Format**: `[aspect] [SEP] [text]`
   - Example: `"food [SEP] The food was excellent."`
   
2. **Tokenization**: XLM-RoBERTa tokenizer
   - Max length: 192 tokens
   - Padding: `max_length`
   - Truncation: `True`

3. **Encoding**: XLM-RoBERTa-base
   - Hidden size: 768
   - Layers: 12
   - Attention heads: 12

### Forward Pass

```python
# 1. Tokenize input
input_text = f"{aspect} [SEP] {text}"
encoded = tokenizer(input_text, max_length=192, ...)

# 2. Encode with XLM-RoBERTa
outputs = model(input_ids, attention_mask)
hidden_states = outputs.last_hidden_state  # [batch, seq_len, 768]

# 3. Mean pooling (masked)
mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size())
sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
pooled = sum_hidden / sum_mask  # [batch, 768]

# 4. Regression heads
x = dropout(pooled)
x = fc_layer(x)           # [batch, 768]
x = layer_norm(x)
x = fc_dropout(x)

valence = valence_head(x)  # [batch, 1]
arousal = arousal_head(x)  # [batch, 1]
```

## Training Configuration

### Pretraining
- **Epochs**: 5
- **Batch size**: 4
- **Learning rate**: 1.5e-5
- **Max sequence length**: 192
- **Optimizer**: AdamW
- **Loss**: MSE (Valence + Arousal)
- **Dropout**: 0.1 (base), 0.3 (FC layer)
- **Validation split**: 90% train / 10% validation

### Fine-tuning
- **Epochs**: 5 (with early stopping)
- **Batch size**: 4
- **Learning rate**: 1.5e-5
- **Max sequence length**: 192
- **Optimizer**: AdamW
- **Loss**: MSE (Valence + Arousal)
- **Early stopping patience**: 3 epochs
- **Validation split**: 90% train / 10% validation

## Data Format

### Input JSONL Format

```json
{
  "ID": "example_1",
  "Text": "The food was excellent and the service was great.",
  "Aspect_VA": [
    {"Aspect": "food", "VA": "7.5#6.8"},
    {"Aspect": "service", "VA": "8.2#7.1"}
  ]
}
```

### Output JSONL Format

```json
{
  "ID": "example_1",
  "Text": "The food was excellent and the service was great.",
  "Aspect_VA": [
    {"Aspect": "food", "VA": "7.45#6.82"},
    {"Aspect": "service", "VA": "8.18#7.09"}
  ]
}
```

## Research Workflow

### Complete Research Pipeline

1. **Data Preparation**
   - Load official training data
   - Split into 80% training / 20% test
   - Process and format for training

2. **Pretraining Phase**
   - Train multilingual model on eng, rus, ukr
   - Learn general VA representations
   - Save pretrained checkpoint

3. **Fine-tuning Phase**
   - Load pretrained model
   - Fine-tune on English domains
   - Apply early stopping
   - Generate predictions

4. **Evaluation**
   - Compute RMSE on test set
   - Generate submission files

### Key Research Decisions

1. **MSE Loss Only**: We use only MSE loss (no CCC, no hybrid losses) for simplicity and direct optimization
2. **Two-Stage Training**: Pretraining on multiple languages → Fine-tuning on target language
3. **Mean Pooling**: Simple and effective pooling strategy
4. **Separate Heads**: Independent regression heads for Valence and Arousal
5. **Early Stopping**: Prevents overfitting during fine-tuning

## Output Files

- **Pretrained models**: `pretraining/models/va_roberta_multilingual_best.pth`
- **Fine-tuned models**: `finetuning/models/va_roberta_{lang}_{domain}_best.pth`
- **Predictions**: `predictions/pred_{lang}_{domain}.jsonl`

## Submission Format

For submission, organize your prediction files in the following structure:

```
subtask_1/
├── pred_eng_restaurant.jsonl
├── pred_eng_laptop.jsonl
└── ... (other language-domain combinations)
```

See `sample_submission_files/subtask_1/` for example submission files. The format should match the output JSONL format described in the Data Format section.

## Evaluation

Use the evaluation script to compute RMSE metrics on your predictions:

```bash
python evaluation_script/metrics_subtask_1_2_3.py \
    -t 1 \
    -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \
    -p predictions/pred_eng_restaurant.jsonl
```

**Parameters:**
- `-t` or `--task`: Task number (1 for DimASR)
- `-g` or `--gold_data_path`: Path to gold/test data
- `-p` or `--pred_data_path`: Path to prediction file
- `--do_norm`: Normalize RMSE (default: True)

**Output:**
- `PCC_V`: Pearson Correlation Coefficient for Valence
- `PCC_A`: Pearson Correlation Coefficient for Arousal
- `RMSE_VA`: Root Mean Squared Error for Valence-Arousal

## Notes

- **Loss Function**: Only MSE is used (no other loss functions)
- **Data Split**: 80% training / 20% test from official training data
- **Pretraining**: Multiple languages (eng, jpn, rus, ukr) for general knowledge
- **Fine-tuning**: English only for domain-specific adaptation
- **Early Stopping**: Used during fine-tuning to prevent overfitting
- **Reproducibility**: Random seed set to 42 for all operations

## Citation

If you use this code, please cite the SemEval-2026 Task 3 paper.

## License

This code is provided for research purposes as part of the SemEval-2026 competition.
