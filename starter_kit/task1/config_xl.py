# Configuration for XLM-RoBERTa-XL Model
# File: config_xl.py

class CFG_XL:
    model_name = "facebook/xlm-roberta-xl"
    max_len = 96  # Further reduced to save memory
    batch_size = 1  # Must be 1 for XL model due to memory constraints
    epochs = 10  # Set to 10 as requested
    lr = 1.5e-5
    dropout = 0.1
    fc_dropout = 0.3
    device = "cuda"  # Will be set to specific GPU by CUDA_VISIBLE_DEVICES
    seed = 42
    early_stopping_patience = 5  # Stop when no improvement for 5 epochs
    gradient_accumulation_steps = 4  # Compensate for batch_size=1
    use_float16 = False  # Will use bfloat16 instead
    use_bfloat16 = True  # Use bfloat16 for better stability
    
    # Pretraining specific
    pretrain_epochs = 5
    
    # Data paths
    train_data_dir = "data/train_80"
    test_data_dir = "data/test_20"
    
    # Languages
    languages = ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']
    
    # Output directories
    pretrain_output_dir = "pretraining/models_xl"
    finetune_output_dir = "finetuning/models_xl"
