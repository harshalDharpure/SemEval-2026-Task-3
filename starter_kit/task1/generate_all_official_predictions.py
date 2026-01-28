#!/usr/bin/env python3
"""
Generate predictions for all official test files using best models
"""
import os
import subprocess
import sys
from pathlib import Path

# Official test files directory
OFFICIAL_TEST_DIR = "/DATA/vaneet_2221cs15/demo/DimABSA2026/task-dataset/track_a/subtask_1"

# Best model configurations
BEST_MODELS = {
    'eng_restaurant': {
        'exp': 'exp3_pretrain_finetune_base_language_specific_eng_finetune',
        'model_file': 'va_roberta_eng_restaurant_best.pth',
        'rmse': 0.5854
    },
    'rus_restaurant': {
        'exp': 'exp3_pretrain_finetune_base_language_specific_rus_finetune',
        'model_file': 'va_roberta_rus_restaurant_best.pth',
        'rmse': 0.4699
    },
    'ukr_restaurant': {
        'exp': 'exp3_pretrain_finetune_base_language_specific_ukr_finetune',
        'model_file': 'va_roberta_ukr_restaurant_best.pth',
        'rmse': 0.5191
    }
}

# For zero-shot languages, use pretrained model
PRETRAINED_MODEL = 'pretraining/models/va_roberta_multilingual_best.pth'

def find_model_checkpoint(exp_name, model_file):
    """Find the best model checkpoint for an experiment"""
    exp_path = Path(f"experiments/{exp_name}")
    
    # Try the specific model file
    model_path = exp_path / model_file
    if model_path.exists():
        return str(model_path)
    
    # Try to find any checkpoint with similar name
    checkpoints = list(exp_path.glob("*.pth"))
    if checkpoints:
        # Sort by modification time
        checkpoints.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        return str(checkpoints[0])
    
    return None

def generate_predictions_for_lang_domain(lang, domain, test_file, output_file):
    """Generate predictions for a language-domain combination"""
    key = f"{lang}_{domain}"
    
    print(f"\n{'='*90}")
    print(f"Generating predictions: {lang} - {domain}")
    print(f"{'='*90}")
    
    # Determine which model to use
    if key in BEST_MODELS:
        model_path = find_model_checkpoint(BEST_MODELS[key]['exp'], BEST_MODELS[key]['model_file'])
        if not model_path or not Path(model_path).exists():
            print(f"  ❌ Model not found for {key}")
            print(f"     Expected: experiments/{BEST_MODELS[key]['exp']}/{BEST_MODELS[key]['model_file']}")
            return False
        print(f"  Using fine-tuned model: {model_path}")
    else:
        # Zero-shot: use pretrained model
        model_path = PRETRAINED_MODEL
        if not Path(model_path).exists():
            print(f"  ❌ Pretrained model not found: {model_path}")
            return False
        print(f"  Using pretrained model (zero-shot): {model_path}")
    
    # Check if test file exists
    if not Path(test_file).exists():
        print(f"  ❌ Test file not found: {test_file}")
        return False
    
    # Generate predictions
    script = "generate_official_test_predictions.py"
    cmd = [
        sys.executable, script,
        '--test_file', test_file,
        '--output_file', output_file,
        '--model_path', model_path,
        '--model_name', 'xlm-roberta-base',
        '--device', 'cuda' if os.system('nvidia-smi > /dev/null 2>&1') == 0 else 'cpu'
    ]
    
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    
    if result.returncode == 0:
        print(f"  ✅ Generated: {output_file}")
        return True
    else:
        print(f"  ❌ Failed to generate predictions")
        return False

def main():
    # Create output directory
    output_dir = Path("submission_official")
    output_dir.mkdir(exist_ok=True)
    subtask_dir = output_dir / "subtask_1"
    subtask_dir.mkdir(exist_ok=True)
    
    print(f"\n{'='*90}")
    print("Generating Predictions for Official Test Files")
    print(f"{'='*90}\n")
    
    # Test files to process
    test_files = [
        ('eng', 'restaurant', f'{OFFICIAL_TEST_DIR}/eng/eng_restaurant_test_task1.jsonl'),
        ('rus', 'restaurant', f'{OFFICIAL_TEST_DIR}/rus/rus_restaurant_test_task1.jsonl'),
        ('ukr', 'restaurant', f'{OFFICIAL_TEST_DIR}/ukr/ukr_restaurant_test_task1.jsonl'),
        ('eng', 'laptop', f'{OFFICIAL_TEST_DIR}/eng/eng_laptop_test_task1.jsonl'),
        ('jpn', 'finance', f'{OFFICIAL_TEST_DIR}/jpn/jpn_finance_test_task1.jsonl'),
        ('jpn', 'hotel', f'{OFFICIAL_TEST_DIR}/jpn/jpn_hotel_test_task1.jsonl'),
        ('zho', 'finance', f'{OFFICIAL_TEST_DIR}/zho/zho_finance_test_task1.jsonl'),
        ('zho', 'laptop', f'{OFFICIAL_TEST_DIR}/zho/zho_laptop_test_task1.jsonl'),
        ('zho', 'restaurant', f'{OFFICIAL_TEST_DIR}/zho/zho_restaurant_test_task1.jsonl'),
        ('tat', 'restaurant', f'{OFFICIAL_TEST_DIR}/tat/tat_restaurant_test_task1.jsonl'),
    ]
    
    success_count = 0
    for lang, domain, test_file in test_files:
        output_file = subtask_dir / f"pred_{lang}_{domain}.jsonl"
        
        if generate_predictions_for_lang_domain(lang, domain, test_file, str(output_file)):
            success_count += 1
    
    print(f"\n{'='*90}")
    print(f"✅ Generated {success_count}/{len(test_files)} prediction files")
    print(f"   Output directory: {output_dir}")
    print(f"{'='*90}\n")
    
    return success_count == len(test_files)

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
