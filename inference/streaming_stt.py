import torch
import torchaudio
import pyaudio
import numpy as np
import time

# Absolute imports based on our project structure
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_modules.audio_processing import SileroVAD
from data_modules.feature_extraction import FeatureExtractor
from acoustic_model.rnnt import MultilingualConformerRNNT
from decoder.beam_search import BeamSearchDecoder

class StreamingSTT:
    def __init__(self, model_path=None, vocab_path=None, lang_token="<hi>"):
        self.sample_rate = 16000
        self.chunk_size = 4000 # 250 ms chunks (16000 * 0.25)
        
        # Audio & PyAudio
        self.p = pyaudio.PyAudio()
        self.stream = None
        self.buffer = []
        
        # Modules
        self.vad = SileroVAD(sample_rate=self.sample_rate)
        self.feature_extractor = FeatureExtractor(sample_rate=self.sample_rate)
        
        # Vocab (Mocked if not provided)
        if vocab_path:
            with open(vocab_path, "r", encoding="utf-8") as f:
                self.vocab = [line.strip() for line in f]
        else:
            # Mock vocabulary + language tokens
            self.vocab = ["<blank>", "<mr>", "<hi>", "<en>"] + [chr(i) for i in range(2304, 2432)] # Devanagari range mockup
            self.vocab += list("abcdefghijklmnopqrstuvwxyz")
            
        self.blank_id = 0
            
        # Model
        self.model = MultilingualConformerRNNT(vocab_size=len(self.vocab))
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()
        
        # Decoder
        self.decoder = BeamSearchDecoder(self.model, self.vocab, blank_id=self.blank_id)
        
        self.lang_token = lang_token
        self.lang_token_id = self.vocab.index(lang_token) if lang_token in self.vocab else 2 # default <hi>
        
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Standard PyAudio callback for non-blocking stream."""
        # Convert byte data to float32 numpy array
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        self.buffer.append(audio_data)
        return (in_data, pyaudio.paContinue)
        
    def start_stream(self):
        print(f"Starting audio stream... (Target Language: {self.lang_token})")
        self.stream = self.p.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size,
            stream_callback=self._audio_callback
        )
        self.stream.start_stream()
        
    def stop_stream(self):
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.p.terminate()
        
    def run_inference(self):
        try:
            print("Listening... Press Ctrl+C to stop.")
            audio_accum = np.array([], dtype=np.float32)
            
            while True:
                if len(self.buffer) > 0:
                    chunk = self.buffer.pop(0)
                    audio_accum = np.concatenate([audio_accum, chunk])
                    
                    # Process every 1 second
                    if len(audio_accum) >= self.sample_rate:
                        waveform = torch.tensor(audio_accum).unsqueeze(0) # (1, time)
                        
                        # 1. VAD check
                        timestamps = self.vad.get_speech_segments(waveform)
                        if timestamps:
                            # 2. Raw acoustic features (Wav2Vec2 natively accepts 16k waveform)
                            # Shape expected by encoder: (1, time). Waveform is already (1, time)
                            features = waveform
                            
                            # 3. Acoustic Model Forward
                            with torch.no_grad():
                                enc_out = self.model.get_encoder_out(features) # (1, time_subsampled, dim)
                                
                                # 4. Decode
                                # Force language token
                                dec_out = self.decoder.decode(enc_out[0]) # drop batch dim for specific decoder implementation
                                
                                # Optional: In a full system, we inject the language token at transcription start if known
                                tokens = [self.vocab[i] for i in dec_out]
                                text = "".join(tokens).replace(" ", " ")
                                
                                print(f"[{self.lang_token.replace('<', '').replace('>', '').upper()}] {text}", end='\r', flush=True)
                        else:
                            # Print a little marker if silent
                            print(f"[{self.lang_token.replace('<', '').replace('>', '').upper()}] <Silence>", end='\r', flush=True)
                        
                        # Slide window (overlap-add could be used, but keeping simple windowing here)
                        audio_accum = audio_accum[-self.sample_rate//2:] # keep 0.5 sec overlap
                else:
                    time.sleep(0.01)
                    
        except KeyboardInterrupt:
            print("\nStopping...")
            self.stop_stream()

if __name__ == "__main__":
    stt = StreamingSTT(lang_token="<hi>")
    stt.start_stream()
    stt.run_inference()
