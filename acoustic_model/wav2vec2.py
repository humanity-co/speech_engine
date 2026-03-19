import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

class Wav2Vec2Encoder(nn.Module):
    """
    Wraps a pretrained HuggingFace Wav2Vec2 model to act as our acoustic feature encoder.
    This replaces our scratch-built Conformer to drastically reduce training time and data needs,
    while still integrating with our custom RNN-T prediction/joint networks.
    """
    def __init__(self, pretrained_model_name="facebook/wav2vec2-base", d_model=256, freeze_feature_extractor=True):
        super(Wav2Vec2Encoder, self).__init__()
        
        # Load the pretrained model
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(pretrained_model_name)
        
        if freeze_feature_extractor:
            # It's standard to freeze the CNN feature extractor part
            self.wav2vec2.feature_extractor._freeze_parameters()

        # Wav2Vec2 base outputs 768-dim features. We project this to our RNN-T d_model
        # (or whatever dimension our Joint Network expects).
        self.output_dim = self.wav2vec2.config.hidden_size # usually 768
        self.projection = nn.Linear(self.output_dim, d_model) if self.output_dim != d_model else nn.Identity()

    def forward(self, waveform_16k, lengths=None):
        """
        waveform_16k: (batch, time) RAW audio samples at 16000 Hz. 
        Note: Wav2Vec2 usually takes raw wave, not log-mel spectrograms.
        """
        # Ensure it's 2D: (batch, time)
        if waveform_16k.dim() == 3 and waveform_16k.size(1) == 1:
            waveform_16k = waveform_16k.squeeze(1)
        
        outputs = self.wav2vec2(waveform_16k)
        
        # Hidden states: (batch, subsampled_time, hidden_size)
        hidden_states = outputs.last_hidden_state
        
        # Project to custom RNN-T dimension
        projected = self.projection(hidden_states)
        
        return projected
