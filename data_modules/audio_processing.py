import torch
import torchaudio
import librosa
import numpy as np

class AudioPreprocessor:
    def __init__(self, sample_rate=16000):
        self.target_sample_rate = sample_rate

    def load_audio(self, file_path):
        """Loads audio and converts to the target sample rate."""
        waveform, sr = torchaudio.load(file_path)
        
        # Convert to mono if it's stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Resample if needed
        if sr != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.target_sample_rate)
            waveform = resampler(waveform)
            
        return waveform

    def normalize_amplitude(self, waveform):
        """Normalize amplitude to be strictly between -1.0 and 1.0"""
        max_val = torch.max(torch.abs(waveform))
        if max_val > 0:
            waveform = waveform / max_val
        return waveform

    def remove_dc_offset(self, waveform):
        """Remove DC offset by subtracting the mean."""
        return waveform - torch.mean(waveform)

    def process(self, file_path=None, waveform=None):
        """Full audio preprocessing pipeline."""
        if waveform is None and file_path is not None:
            waveform = self.load_audio(file_path)
        elif waveform is None:
            raise ValueError("Either file_path or waveform must be provided.")
            
        waveform = self.remove_dc_offset(waveform)
        waveform = self.normalize_amplitude(waveform)
        
        return waveform

class SileroVAD:
    """Wrapper for Silero VAD to detect speech segments."""
    def __init__(self, sample_rate=16000):
        self.model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        self.get_speech_timestamps = utils[0]
        self.sample_rate = sample_rate

    def get_speech_segments(self, waveform, threshold=0.5):
        """Returns physical timestamps of speech in exactly 16000 Hz."""
        # Ensure it's 1D for VAD
        wav_1d = waveform.squeeze()
        timestamps = self.get_speech_timestamps(wav_1d, self.model, sampling_rate=self.sample_rate, threshold=threshold)
        return timestamps

    def remove_silence(self, waveform, threshold=0.5):
        """Returns a concatenated waveform with silence removed."""
        timestamps = self.get_speech_segments(waveform, threshold)
        if not timestamps:
            return waveform # If no speech detected, return original (or empty)
            
        speech_chunks = [waveform[:, ts['start']:ts['end']] for ts in timestamps]
        return torch.cat(speech_chunks, dim=1)
