from transformers import BertModel
import torch.nn as nn
import torch.nn.functional as F
import torch


class DimABSA(nn.Module):
    def __init__(self, hidden_size, bert_model_type, num_category):

        super(DimABSA, self).__init__()

        self.bert = BertModel.from_pretrained(bert_model_type)

        self.classifier_a_start = nn.Linear(hidden_size, 2)
        self.classifier_a_end = nn.Linear(hidden_size, 2)
        self.classifier_ao_start = nn.Linear(hidden_size, 2)
        self.classifier_ao_end = nn.Linear(hidden_size, 2)
        self.classifier_o_start = nn.Linear(hidden_size, 2)
        self.classifier_o_end = nn.Linear(hidden_size, 2)
        self.classifier_oa_start = nn.Linear(hidden_size, 2)
        self.classifier_oa_end = nn.Linear(hidden_size, 2)
        self.classifier_category = nn.Linear(hidden_size, num_category)
        
        # Hierarchical VA prediction with skip connections
        # First predict Arousal (A Score)
        self.fc_arousal_1 = nn.Linear(hidden_size, hidden_size)
        self.dropout_arousal = nn.Dropout(0.1)
        self.classifier_arousal = nn.Linear(hidden_size, 1)
        
        # Then predict Valence (V Score) using both embeddings (skip) and Arousal
        self.fc_valence_1 = nn.Linear(hidden_size, hidden_size)
        self.fc_valence_2 = nn.Linear(hidden_size + 1, hidden_size)  # +1 for arousal score
        self.dropout_valence = nn.Dropout(0.1)
        self.classifier_valence = nn.Linear(hidden_size, 1)
        

    def forward(self, query_tensor, query_mask, query_seg, step):

        hidden_states = self.bert(query_tensor, attention_mask=query_mask, token_type_ids=query_seg)[0]
        if step == 'A':
            predict_start = self.classifier_a_start(hidden_states)
            predict_end = self.classifier_a_end(hidden_states)
            return predict_start, predict_end
        elif step == 'O':
            predict_start = self.classifier_o_start(hidden_states)
            predict_end = self.classifier_o_end(hidden_states)
            return predict_start, predict_end
        elif step == 'AO':
            predict_start = self.classifier_ao_start(hidden_states)
            predict_end = self.classifier_ao_end(hidden_states)
            return predict_start, predict_end
        elif step == 'OA':
            predict_start = self.classifier_oa_start(hidden_states)
            predict_end = self.classifier_oa_end(hidden_states)
            return predict_start, predict_end
        elif step == 'C':
            category_hidden_states = hidden_states[:, 0, :]
            category_scores = self.classifier_category(category_hidden_states)
            return category_scores
        elif step == 'Valence':
            # Hierarchical prediction: predict arousal from same query, then valence
            valence_hidden_states = hidden_states[:, 0, :]
            # Get embeddings (skip connection)
            embeddings = valence_hidden_states
            
            # Always predict arousal from the same query for consistency
            # This ensures arousal and valence are predicted from the same context
            arousal_intermediate = F.relu(self.fc_arousal_1(valence_hidden_states))
            arousal_intermediate = self.dropout_arousal(arousal_intermediate)
            arousal_score = self.classifier_arousal(arousal_intermediate).squeeze(-1)
            
            # Combine embeddings (skip) with arousal score
            combined_features = torch.cat([embeddings, arousal_score.unsqueeze(-1)], dim=-1)
            valence_intermediate = F.relu(self.fc_valence_2(combined_features))
            valence_intermediate = self.dropout_valence(valence_intermediate)
            valence_scores = self.classifier_valence(valence_intermediate).squeeze(-1)
            
            return valence_scores
        elif step == 'Arousal':
            # Predict Arousal first (A Score)
            arousal_hidden_states = hidden_states[:, 0, :]
            arousal_intermediate = F.relu(self.fc_arousal_1(arousal_hidden_states))
            arousal_intermediate = self.dropout_arousal(arousal_intermediate)
            arousal_scores = self.classifier_arousal(arousal_intermediate).squeeze(-1)
            return arousal_scores
        elif step == 'VA':  # Combined prediction for training efficiency
            # Predict both VA hierarchically
            va_hidden_states = hidden_states[:, 0, :]
            embeddings = va_hidden_states
            
            # First: Arousal (A Score)
            arousal_intermediate = F.relu(self.fc_arousal_1(va_hidden_states))
            arousal_intermediate = self.dropout_arousal(arousal_intermediate)
            arousal_scores = self.classifier_arousal(arousal_intermediate).squeeze(-1)
            
            # Second: Valence (V Score) using embeddings (skip) + arousal
            combined_features = torch.cat([embeddings, arousal_scores.unsqueeze(-1)], dim=-1)
            valence_intermediate = F.relu(self.fc_valence_2(combined_features))
            valence_intermediate = self.dropout_valence(valence_intermediate)
            valence_scores = self.classifier_valence(valence_intermediate).squeeze(-1)
            
            return valence_scores, arousal_scores
        else:
            raise KeyError('step error.')
