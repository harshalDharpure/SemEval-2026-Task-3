#!/usr/bin/env python3
"""
Improved VA-RoBERTa Model with:
1. Separate pathways for Valence and Arousal (arousal-focused)
2. Support for both base and large models
3. Enhanced feature extraction for emotional intensity
"""
import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig

class ImprovedVARoBERTaModel(nn.Module):
    """Improved VA-RoBERTa Model with separate pathways and arousal focus"""
    
    def __init__(self, model_name, dropout=0.1, fc_dropout=0.2, arousal_weight=1.5):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.fc_dropout = nn.Dropout(fc_dropout)
        self.arousal_weight = arousal_weight
        
        hidden_size = self.config.hidden_size
        
        # Shared feature extraction
        self.shared_fc = nn.Linear(hidden_size, hidden_size)
        self.shared_layer_norm = nn.LayerNorm(hidden_size)
        
        # Separate pathways for Valence and Arousal
        # Valence pathway (simpler, as it's already performing well)
        self.valence_fc = nn.Linear(hidden_size, hidden_size // 2)
        self.valence_layer_norm = nn.LayerNorm(hidden_size // 2)
        self.valence_head = nn.Linear(hidden_size // 2, 1)
        
        # Arousal pathway (more complex, to capture emotional intensity)
        self.arousal_fc1 = nn.Linear(hidden_size, hidden_size)
        self.arousal_fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.arousal_layer_norm1 = nn.LayerNorm(hidden_size)
        self.arousal_layer_norm2 = nn.LayerNorm(hidden_size // 2)
        self.arousal_attention = nn.MultiheadAttention(hidden_size, num_heads=8, batch_first=True)
        self.arousal_head = nn.Linear(hidden_size // 2, 1)
        
        # Feature enhancement for emotional intensity
        self.intensity_conv = nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1)
        self.intensity_pool = nn.AdaptiveMaxPool1d(1)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with better initialization"""
        # Shared layers
        nn.init.xavier_uniform_(self.shared_fc.weight)
        nn.init.zeros_(self.shared_fc.bias)
        
        # Valence pathway
        nn.init.xavier_uniform_(self.valence_fc.weight)
        nn.init.zeros_(self.valence_fc.bias)
        nn.init.xavier_uniform_(self.valence_head.weight)
        nn.init.zeros_(self.valence_head.bias)
        
        # Arousal pathway (more careful initialization)
        nn.init.xavier_uniform_(self.arousal_fc1.weight)
        nn.init.zeros_(self.arousal_fc1.bias)
        nn.init.xavier_uniform_(self.arousal_fc2.weight)
        nn.init.zeros_(self.arousal_fc2.bias)
        nn.init.xavier_uniform_(self.arousal_head.weight)
        nn.init.zeros_(self.arousal_head.bias)
        
        # Intensity features
        nn.init.xavier_uniform_(self.intensity_conv.weight)
        nn.init.zeros_(self.intensity_conv.bias)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state  # [batch, seq_len, hidden_size]
        
        # Mean pooling
        mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        pooled = sum_hidden / sum_mask  # [batch, hidden_size]
        
        # Shared feature extraction
        shared = self.dropout(pooled)
        shared = self.shared_fc(shared)
        shared = self.shared_layer_norm(shared)
        shared = self.fc_dropout(shared)
        
        # Valence pathway (simpler)
        valence_path = self.valence_fc(shared)
        valence_path = self.valence_layer_norm(valence_path)
        valence_path = self.dropout(valence_path)
        valence = self.valence_head(valence_path).squeeze(-1)
        
        # Arousal pathway (more complex, with attention and intensity features)
        # Intensity features from sequence
        hidden_transposed = hidden_states.transpose(1, 2)  # [batch, hidden_size, seq_len]
        intensity_features = self.intensity_conv(hidden_transposed)
        intensity_features = self.intensity_pool(intensity_features).squeeze(-1)  # [batch, hidden_size]
        
        # Combine shared features with intensity features
        arousal_input = shared + intensity_features
        arousal_input = self.arousal_layer_norm1(arousal_input)
        
        # Self-attention for arousal (to capture emotional intensity patterns)
        arousal_attn_input = hidden_states  # Use full sequence for attention
        # Create padding mask (True for padding tokens)
        padding_mask = ~attention_mask.bool() if attention_mask is not None else None
        arousal_attn_output, _ = self.arousal_attention(
            arousal_attn_input, arousal_attn_input, arousal_attn_input,
            key_padding_mask=padding_mask
        )
        # Pool attention output
        attn_mask_expanded = attention_mask.unsqueeze(-1).expand(arousal_attn_output.size()).float()
        attn_sum = torch.sum(arousal_attn_output * attn_mask_expanded, dim=1)
        attn_pooled = attn_sum / torch.clamp(attn_mask_expanded.sum(dim=1), min=1e-9)
        
        # Combine pooled attention with intensity features
        arousal_combined = arousal_input + attn_pooled
        arousal_path = self.arousal_fc1(arousal_combined)
        arousal_path = self.arousal_layer_norm1(arousal_path)
        arousal_path = self.dropout(arousal_path)
        arousal_path = self.arousal_fc2(arousal_path)
        arousal_path = self.arousal_layer_norm2(arousal_path)
        arousal_path = self.fc_dropout(arousal_path)
        arousal = self.arousal_head(arousal_path).squeeze(-1)
        
        return valence, arousal
