# Using HuggingFace Token for mDeBERTa Model

## Why Use HF Token?

The `microsoft/mdeberta-v3-base` model file appears to be corrupted in the public cache. Using a HuggingFace token with authentication may help:
1. Access a different/cleaner version of the model
2. Bypass cache issues
3. Get better download rates

## How to Set HF Token

### Option 1: Environment Variable (Recommended)
```bash
export HF_TOKEN="your_huggingface_token_here"
export HUGGINGFACE_TOKEN="your_huggingface_token_here"  # Alternative name
```

### Option 2: In the Command
```bash
HF_TOKEN="your_token" python3 run_experiments.py --experiment 3 --model_size mdeberta ...
```

### Option 3: Set in Script
Add to your shell profile (`~/.bashrc` or `~/.zshrc`):
```bash
export HF_TOKEN="your_huggingface_token_here"
```

## Get Your HuggingFace Token

1. Go to https://huggingface.co/settings/tokens
2. Create a new token (read access is sufficient)
3. Copy the token
4. Set it as environment variable

## Run Experiment with Token

```bash
cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1
export HF_TOKEN="your_token_here"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH"
export HF_HUB_DISABLE_EXPERIMENTAL_WARNING=1
export TOKENIZERS_PARALLELISM=false

CUDA_VISIBLE_DEVICES=2 python3 run_experiments.py \
    --experiment 3 \
    --model_size mdeberta \
    --data_structure language_specific \
    --languages eng rus ukr jpn tat zho \
    --gpu 2 \
    > experiments/logs/exp3_mdeberta_with_token.log 2>&1 &
```

## What the Code Does

The updated `pretrain_mdeberta.py` will:
1. Check for `HF_TOKEN` or `HUGGINGFACE_TOKEN` environment variable
2. Login to HuggingFace Hub if token is found
3. Clear cache and force fresh download
4. Use token for authenticated download

---

**Note**: If you provide a token, the script will automatically use it. No code changes needed!
