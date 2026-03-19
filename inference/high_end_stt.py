import warnings
warnings.filterwarnings("ignore")

import torch
import torchaudio
import pyaudio
import numpy as np
import argparse
import time

from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import transformers
transformers.logging.set_verbosity_error()

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_modules.audio_processing import SileroVAD
from acoustic_model.rnnt import MultilingualConformerRNNT
from decoder.beam_search import BeamSearchDecoder

class HighEndSTT:
    def __init__(self, model_id=None, checkpoint_path=None, vocab_path=None):
        """
        Supports both Pretrained Wav2Vec2 CTC and Custom Conformer RNN-T models.
        """
        self.sample_rate = 16000
        self.chunk_size = 4000 
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.p = pyaudio.PyAudio()
        self.stream = None
        self.buffer = []
        self.vad = SileroVAD(sample_rate=self.sample_rate)
        
        self.checkpoint_path = checkpoint_path
        self.model_id = model_id
        
        if checkpoint_path:
            print(f"Loading Custom Checkpoint: {checkpoint_path}...")
            if not vocab_path:
                vocab_path = os.path.join(os.path.dirname(__file__), '..', 'data_modules', 'vocab.txt')
            
            with open(vocab_path, "r", encoding="utf-8") as f:
                self.vocab = [line.strip() for line in f]
            
            self.model = MultilingualConformerRNNT(vocab_size=len(self.vocab))
            self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
            self.model.to(self.device).eval()
            self.decoder = BeamSearchDecoder(self.model, self.vocab, blank_id=0)
            self.is_custom = True
        else:
            print(f"Loading Pretrained Engine: {model_id}...")
            self.processor = Wav2Vec2Processor.from_pretrained(model_id)
            self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device).eval()
            self.is_custom = False

        print("Engine Ready!")

    def _audio_callback(self, in_data, frame_count, time_info, status):
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        self.buffer.append(audio_data)
        return (in_data, pyaudio.paContinue)
        
    def start_stream(self):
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

    def run_inference(self, lang="hindi"):
        title = f"Custom {lang.capitalize()}" if self.is_custom else f"Wav2Vec2 {lang.capitalize()}"
        print(f"🎙️ Listening... Speak into the mic! ({title}) (Press Ctrl+C to stop)")
        audio_accum = np.array([], dtype=np.float32)
        
        try:
            while True:
                if len(self.buffer) > 0:
                    chunk = self.buffer.pop(0)
                    audio_accum = np.concatenate([audio_accum, chunk])
                    
                    # Process every 2 seconds for context
                    if len(audio_accum) >= self.sample_rate * 2:
                        waveform = torch.tensor(audio_accum).unsqueeze(0)
                        
                        # VAD Check
                        timestamps = self.vad.get_speech_segments(waveform)
                        if timestamps:
                            with torch.no_grad():
                                if self.is_custom:
                                    features = waveform.to(self.device)
                                    enc_out = self.model.get_encoder_out(features)
                                    dec_out = self.decoder.decode(enc_out[0])
                                    tokens = [self.vocab[i] for i in dec_out]
                                    transcription = "".join(tokens).replace(" ", " ").strip()
                                    # Clean special tokens
                                    for t in ["<hi>", "<mr>", "<en>", "<unk>", "<blank>"]:
                                        transcription = transcription.replace(t, "")
                                else:
                                    input_values = self.processor(
                                        audio_accum, 
                                        sampling_rate=self.sample_rate, 
                                        return_tensors="pt"
                                    ).input_values.to(self.device)
                                    logits = self.model(input_values).logits
                                    predicted_ids = torch.argmax(logits, dim=-1)
                                    transcription = self.processor.batch_decode(predicted_ids)[0]
                            
                            if transcription.strip():
                                sys.stdout.write(f"\r\033[K\033[1;36m[Engine Output] \033[0;32m{transcription}\033[0m")
                                sys.stdout.flush()
                        
                        audio_accum = audio_accum[-self.sample_rate:] 
                else:
                    time.sleep(0.01)
                    
        except KeyboardInterrupt:
            print("\nStopping engine...")
            self.stop_stream()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="High-End Streaming STT")
    parser.add_argument("--lang", type=str, default="hindi", choices=["hindi", "marathi"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to custom .pt checkpoint")
    parser.add_argument("--vocab", type=str, default=None, help="Path to vocab.txt")
    args = parser.parse_args()
    
    models = {
        "hindi": "theainerd/Wav2Vec2-large-xlsr-hindi",
        "marathi": "sumedh/wav2vec2-large-xlsr-marathi"
    }
    
    # Auto-detect local checkpoint if not specified and available
    checkpoint = args.checkpoint
    if not checkpoint:
        local_cp = "conformer_rnnt_epoch_50.pt"
        if os.path.exists(local_cp):
            checkpoint = local_cp
            print(f"Auto-detected local checkpoint: {local_cp}")

    stt = HighEndSTT(model_id=models[args.lang], checkpoint_path=checkpoint, vocab_path=args.vocab)
    stt.start_stream()
    stt.run_inference(lang=args.lang)
