import os
import torch
import torchaudio
import pandas as pd

def create_dummy_dataset(output_dir):
    """
    Creates a 5-second sine wave 'speech' file and a dummy transcript.
    This serves as our functional proof that the whole architecture executes
    without needing massive remote dataset downloads.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate 3 seconds of a 440Hz sine wave as dummy audio
    sample_rate = 16000
    duration = 3
    t = torch.linspace(0, duration, int(sample_rate * duration))
    waveform = torch.sin(2 * torch.pi * 440.0 * t).unsqueeze(0) # (1, time)
    
    audio_path = os.path.join(output_dir, "dummy_audio_1.wav")
    torchaudio.save(audio_path, waveform, sample_rate)
    
    # Dummy manifest
    data = [{
        "audio_path": audio_path,
        "transcript": "<hi> namaste" # arbitrary text with language token
    }]
    
    df = pd.DataFrame(data)
    manifest_path = os.path.join(output_dir, "dummy_train.csv")
    df.to_csv(manifest_path, index=False)
    
    print(f"Created dummy dataset at {manifest_path}")

if __name__ == "__main__":
    create_dummy_dataset("../datasets/dummy")
