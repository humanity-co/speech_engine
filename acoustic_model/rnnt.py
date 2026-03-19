import torch
import torch.nn as nn
from acoustic_model.wav2vec2 import Wav2Vec2Encoder

class PredictionNetwork(nn.Module):
    """RNN Prediction Network (Language Model component of RNN-T)"""
    def __init__(self, vocab_size, embed_dim=256, hidden_size=512, num_layers=2, dropout=0.1):
        super(PredictionNetwork, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, targets, hidden=None):
        """
        targets: (batch, seq_len)
        """
        embedded = self.embedding(targets)
        out, hidden = self.lstm(embedded, hidden)
        return out, hidden

    def init_hidden(self, batch_size, device):
        return (
            torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device),
            torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        )

class JointNetwork(nn.Module):
    """Joint Network combining Encoder and Prediction logic"""
    def __init__(self, encoder_dim=256, prediction_dim=512, joint_dim=512, vocab_size=1000):
        super(JointNetwork, self).__init__()
        
        self.linear_enc = nn.Linear(encoder_dim, joint_dim)
        self.linear_pred = nn.Linear(prediction_dim, joint_dim)
        self.activation = nn.Tanh() # Commonly Tanh or ReLU
        self.output_linear = nn.Linear(joint_dim, vocab_size)

    def forward(self, encoder_out, predictor_out):
        """
        encoder_out: (batch, time, encoder_dim)
        predictor_out: (batch, target_len, prediction_dim)
        """
        # Expand dimensions for Broadcasting: (B, T, U, dim)
        enc = self.linear_enc(encoder_out).unsqueeze(2)
        pred = self.linear_pred(predictor_out).unsqueeze(1)
        
        joint = enc + pred
        joint = self.activation(joint)
        
        logits = self.output_linear(joint)
        return logits

class MultilingualConformerRNNT(nn.Module):
    """Full Multilingual Conformer RNN-T Model"""
    def __init__(self, input_dim=80, vocab_size=1000, 
                 encoder_dim=256, encoder_layers=12, encoder_heads=4,
                 pred_embed_dim=256, pred_hidden_dim=512, pred_layers=2,
                 joint_dim=512):
        super(MultilingualConformerRNNT, self).__init__()
        
        self.encoder = Wav2Vec2Encoder(
            pretrained_model_name="facebook/wav2vec2-base", 
            d_model=encoder_dim
        )
        
        self.predictor = PredictionNetwork(
            vocab_size=vocab_size, 
            embed_dim=pred_embed_dim, 
            hidden_size=pred_hidden_dim, 
            num_layers=pred_layers
        )
        
        self.joint = JointNetwork(
            encoder_dim=encoder_dim,
            prediction_dim=pred_hidden_dim,
            joint_dim=joint_dim,
            vocab_size=vocab_size
        )
        
        self.vocab_size = vocab_size

    def forward(self, speech, speech_lengths, targets, target_lengths):
        """
        Calculates RNN-T forward pass (typically used for loss calculation)
        targets should have <blank> at index 0 for torchaudio RNN-T loss
        """
        # Padding targets with <blank> (usually 0) at the beginning for prediction network
        blank_pad = torch.zeros((targets.size(0), 1), dtype=torch.long, device=targets.device)
        pred_inputs = torch.cat([blank_pad, targets], dim=1)
        
        enc_out = self.encoder(speech, speech_lengths)
        pred_out, _ = self.predictor(pred_inputs)
        
        logits = self.joint(enc_out, pred_out)
        return logits

    def get_encoder_out(self, speech, speech_lengths=None):
        return self.encoder(speech, speech_lengths)
