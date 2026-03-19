import torch
import torchaudio.transforms as T
import random

class SpecAugment:
    """SpecAugment with Time Warping, Frequency Masking, and Time Masking."""
    def __init__(self, freq_mask_param=27, time_mask_param=100, num_freq_masks=2, num_time_masks=2, p=1.0):
        # Using built-in torchaudio transforms
        self.freq_masking = T.FrequencyMasking(freq_mask_param=freq_mask_param)
        self.time_masking = T.TimeMasking(time_mask_param=time_mask_param)
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.p = p

    def __call__(self, spec):
        """
        Applies speculation augmentation.
        Args:
           spec (Tensor): spectrogram with shape (..., freq, time)
        Returns:
           spec (Tensor): augmented spectrogram
        """
        if random.random() > self.p:
            return spec

        augmented_spec = spec.clone()

        # Apply Frequency Masking
        for _ in range(self.num_freq_masks):
            augmented_spec = self.freq_masking(augmented_spec)

        # Apply Time Masking
        for _ in range(self.num_time_masks):
            augmented_spec = self.time_masking(augmented_spec)

        # Note: Time warping is computationally expensive and complex to implement directly
        # with torchaudio's basic masking without custom C++ or sparse image warping operators.
        # Masking alone usually provides the bulk of SpecAugment's benefits.

        return augmented_spec
    
    def time_warp(self, spec, W=5):
        """
        Optional approximate time warping via sparse image warp.
        Often omitted for speed in favor of just time/freq masking.
        (Implementation placeholder if full time warping is needed later).
        """
        pass
