# Configuration for mDeBERTa-v3 Model
# File: config_mdeberta.py

class CFG_MDEBERTA:
    model_name = "microsoft/mdeberta-v3-base"
    # Note: If tokenization fails, try: "microsoft/mdeberta-v3-base" with fresh cache
    max_len = 192
    batch_size = 4
    epochs = 15
    lr = 1.5e-5
    dropout = 0.1
    fc_dropout = 0.3
    device = "cuda"
    seed = 42
    early_stopping_patience = 50  # Train until good RMSE
    gradient_accumulation_steps = 1
    use_float16 = True  # Mixed precision training
    
    # Pretraining specific
    pretrain_epochs = 5
    
    # Data paths
    train_data_dir = "data/train_80"
    test_data_dir = "data/test_20"
    
    # Languages
    languages = ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']
    
    # Output directories
    pretrain_output_dir = "pretraining/models_mdeberta"
    finetune_output_dir = "finetuning/models_mdeberta"
