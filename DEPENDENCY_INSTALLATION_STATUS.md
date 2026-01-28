# Dependency Installation Status

**Date**: 2026-01-26  
**Status**: ⚠️ **Dependencies Need to be Installed**

---

## Current Situation

### ✅ What's Ready:
- **GPU Resources**: 5x NVIDIA A100-PCIE-40GB GPUs available and free
- **Experiment Scripts**: All scripts created and ready to run
- **Data**: Data files are in place
- **Code**: All experiment code is ready

### ❌ What's Missing:
- **Python pip**: Not installed on the system
- **PyTorch**: Not installed
- **Transformers**: Not installed  
- **Other dependencies**: numpy, scikit-learn, pandas, tqdm

---

## Required Dependencies

From `requirements.txt`:
```
torch>=1.9.0
transformers>=4.20.0
numpy>=1.21.0
```

Additional dependencies needed (from code analysis):
```
scikit-learn>=1.0.0
pandas>=1.3.0
tqdm>=4.60.0
```

---

## Installation Options

### Option 1: Install pip via system package manager (Recommended)
```bash
sudo apt install python3-pip python3-venv
```

Then create virtual environment and install:
```bash
cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install scikit-learn pandas tqdm
```

### Option 2: Use conda/miniconda (if available)
```bash
# If conda is available
conda create -n semeval python=3.8
conda activate semeval
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install transformers numpy scikit-learn pandas tqdm
```

### Option 3: Manual installation with get-pip.py
```bash
cd /tmp
python3 -c "import urllib.request; urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', 'get-pip.py')"
python3 get-pip.py --user --break-system-packages
export PATH="$HOME/.local/bin:$PATH"
pip install --user --break-system-packages torch transformers numpy scikit-learn pandas tqdm
```

---

## After Installation: Run Experiments

Once dependencies are installed, run:

```bash
cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1

# If using venv, activate it first:
source ../../venv/bin/activate

# Then run the experiments:
bash run_large_xl_experiments.sh
```

Or manually:
```bash
# Exp1 Large
CUDA_VISIBLE_DEVICES=0 python3 run_experiments.py --experiment 1 --model_size large --data_structure language_specific --languages eng rus ukr jpn tat zho --gpu 0 > experiments/logs/exp1_large.log 2>&1 &

# Exp3 Large  
CUDA_VISIBLE_DEVICES=1 python3 run_experiments.py --experiment 3 --model_size large --data_structure language_specific --languages eng rus ukr jpn tat zho --gpu 1 > experiments/logs/exp3_large.log 2>&1 &

# Exp1 XL
CUDA_VISIBLE_DEVICES=2 python3 run_experiments.py --experiment 1 --model_size xl --data_structure language_specific --languages eng rus ukr jpn tat zho --gpu 2 > experiments/logs/exp1_xl.log 2>&1 &

# Exp3 XL
CUDA_VISIBLE_DEVICES=3 python3 run_experiments.py --experiment 3 --model_size xl --data_structure language_specific --languages eng rus ukr jpn tat zho --gpu 3 > experiments/logs/exp3_xl.log 2>&1 &
```

---

## Verification

After installation, verify with:
```bash
python3 -c "import torch; print('PyTorch:', torch.__version__)"
python3 -c "import transformers; print('Transformers:', transformers.__version__)"
python3 -c "import numpy; print('NumPy:', numpy.__version__)"
```

---

## Next Steps

1. **Install dependencies** using one of the options above
2. **Verify installation** with the verification commands
3. **Run experiments** using the provided scripts
4. **Monitor progress** using the log files

---

## Files Ready to Use

- ✅ `starter_kit/task1/run_large_xl_experiments.sh` - Automated experiment runner
- ✅ `starter_kit/task1/run_experiments.py` - Main experiment script
- ✅ `EXPERIMENT_SETUP_INSTRUCTIONS.md` - Detailed setup guide
- ✅ `REMAINING_EXPERIMENTS_SUMMARY.md` - Complete experiment analysis

---

**Status**: Waiting for dependency installation. All scripts and setup are ready.
