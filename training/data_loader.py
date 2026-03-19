import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import torchaudio
from data_modules.audio_processing import AudioPreprocessor

class SpeechDataset(Dataset):
    def __init__(self, manifest_path, vocab_path, max_duration=15.0):
        self.df = pd.read_csv(manifest_path)
        self.preprocessor = AudioPreprocessor(sample_rate=16000)
        self.max_duration = max_duration
        
        # Load vocab
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab = [line.strip() for line in f]
        self.char2id = {c: i for i, c in enumerate(self.vocab)}
        
        # Filter long audio for memory reasons
        # (Assuming you add duration col in preprocessing or check here)

    def __len__(self):
        return len(self.df)

    def text_to_sequence(self, text):
        seq = []
        # First, check for special tokens at the beginning like <hi>, <mr>, <en>
        # These are usually at the start of our transcripts from prepare_data.py
        import re
        special_tokens = ["<hi>", "<mr>", "<en>", "<unk>", "<blank>"]
        
        remaining_text = text
        for token in special_tokens:
            if remaining_text.startswith(token):
                seq.append(self.char2id[token])
                remaining_text = remaining_text[len(token):].strip()
                break
        
        # Then process the rest character by character
        for char in remaining_text:
            if char in self.char2id:
                seq.append(self.char2id[char])
            else:
                seq.append(self.char2id.get('<unk>', 0))
        return seq

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = row['audio_path']
        text = row['transcript']
        
        # Load and preprocess audio (standardizes 16kHz, mono, removes DC, normalizes volume)
        waveform = self.preprocessor.process(file_path=audio_path)
        
        # Wav2Vec2 encoder wants raw waveform (1D sequence of amplitudes)
        features = waveform.squeeze(0)
        
        targets = self.text_to_sequence(text)
        
        return features, torch.tensor(targets, dtype=torch.long)

def collate_fn(batch):
    """
    Pads feature sequences and target sequences to the max length in the batch.
    """
    features, targets = zip(*batch)
    
    # Calculate lengths
    feature_lengths = torch.tensor([f.size(0) for f in features], dtype=torch.long)
    target_lengths = torch.tensor([t.size(0) for t in targets], dtype=torch.long)
    
    # Pad sequences
    features_padded = torch.nn.utils.rnn.pad_sequence(features, batch_first=True, padding_value=0.0)
    # RNN-T Loss blank is 0
    targets_padded = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=0)
    
    return features_padded, feature_lengths, targets_padded, target_lengths
