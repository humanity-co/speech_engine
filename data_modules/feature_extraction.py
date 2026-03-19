import torch
import torchaudio

class FeatureExtractor:
    def __init__(self, sample_rate=16000, n_mels=80, n_mfcc=40, win_length=400, hop_length=160):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        
        # Log-Mel Spectrogram extraction
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=win_length,
            win_length=win_length,
            hop_length=hop_length,
            f_min=0.0,
            f_max=8000.0,
            pad=0,
            n_mels=n_mels,
            power=2.0,
            normalized=False,
        )

        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

        # MFCC extraction (optional)
        self.mfcc = torchaudio.transforms.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={"n_fft": win_length, "hop_length": hop_length, "n_mels": n_mels}
        )

    def extract_log_mel(self, waveform):
        """Extract Log-Mel Spectrograms."""
        mel_spec = self.mel_spectrogram(waveform)
        log_mel_spec = self.amplitude_to_db(mel_spec)
        return log_mel_spec

    def extract_mfcc(self, waveform):
        """Extract MFCC Features."""
        return self.mfcc(waveform)

    def extract_pitch(self, waveform):
        """Extract pitch using compute_kaldi_pitch."""
        # Note: torchaudio.functional.compute_kaldi_pitch is available
        pitch = torchaudio.functional.compute_kaldi_pitch(
            waveform,
            sample_rate=self.sample_rate
        )
        return pitch

    def apply_cmvn(self, features):
        """Apply Cepstral Mean Normalization (CMVN) along the time axis."""
        mean = features.mean(dim=-1, keepdim=True)
        var = features.var(dim=-1, keepdim=True, unbiased=False)
        return (features - mean) / (torch.sqrt(var + 1e-7))

    def extract_features(self, waveform, use_cmvn=True):
        """Extract combined features."""
        log_mel = self.extract_log_mel(waveform)
        
        if use_cmvn:
            log_mel = self.apply_cmvn(log_mel)
            
        return log_mel
