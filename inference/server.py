import sys
import os
import logging
import json
import torch
import numpy as np
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import argparse

# Add project root to path for VAD or other modules if needed
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from transformers import WhisperForConditionalGeneration, WhisperProcessor
import uvicorn
from data_modules.audio_processing import SileroVAD, AudioPreprocessor
from acoustic_model.rnnt import MultilingualConformerRNNT
from decoder.beam_search import BeamSearchDecoder

# Set up logging for transcriptions
LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
TRANSCRIPTION_LOG = os.path.join(LOG_DIR, "transcriptions.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    handlers=[
        logging.FileHandler(TRANSCRIPTION_LOG),
        logging.StreamHandler(sys.stdout)
    ]
)

app = FastAPI()

# Model paths and settings
WHISPER_MODEL = "openai/whisper-small"
CUSTOM_MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'conformer_rnnt_epoch_50.pt'))
VOCAB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_modules', 'vocab.txt'))

class STTEngine:
    def __init__(self):
        self.current_lang = None
        self.engine_type = None # 'whisper' or 'custom'
        
        self.processor = None
        self.model = None
        self.decoder = None
        self.vocab = None
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vad = SileroVAD(sample_rate=16000)
        self.preprocessor = AudioPreprocessor(sample_rate=16000)
        
        print(f"Using device: {self.device}")
        
        # Load vocab for custom model
        if os.path.exists(VOCAB_PATH):
            with open(VOCAB_PATH, "r", encoding="utf-8") as f:
                self.vocab = [line.strip() for line in f]
            print(f"Loaded custom vocabulary from {VOCAB_PATH}")

    def load_model(self, lang):
        # Determine engine type: Custom for hi/mr if checkpoint exists, else Whisper
        target_engine = 'whisper'
        if lang in ['hindi', 'marathi'] and os.path.exists(CUSTOM_MODEL_PATH):
            target_engine = 'custom'
        
        if self.model and self.current_lang == lang and self.engine_type == target_engine:
            return
        
        self.current_lang = lang
        self.engine_type = target_engine

        if target_engine == 'custom':
            print(f"🚀 Loading CUSTOM Trained Engine for {lang} ({os.path.basename(CUSTOM_MODEL_PATH)})...")
            self.model = MultilingualConformerRNNT(vocab_size=len(self.vocab))
            self.model.load_state_dict(torch.load(CUSTOM_MODEL_PATH, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            self.decoder = BeamSearchDecoder(self.model, self.vocab, blank_id=0)
            print("Custom engine loaded successfully.")
        else:
            print(f"📦 Loading Whisper model ({WHISPER_MODEL}) for {lang}...")
            self.processor = WhisperProcessor.from_pretrained(WHISPER_MODEL)
            self.model = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL).to(self.device)
            self.model.eval()
            self.decoder = None
            print("Whisper model loaded successfully.")

    def transcribe(self, audio_data, lang):
        if not self.model:
            return ""
        
        # Audio normalization and preprocessing
        # 1. Convert to tensor if needed (already float32 from JS)
        waveform = torch.from_numpy(audio_data).unsqueeze(0)
        
        # 2. VAD Check directly on raw waveform
        timestamps = self.vad.get_speech_segments(waveform)
        
        # Strict filter to prevent noise-based gibberish
        energy = np.mean(np.abs(audio_data))
        if not timestamps or energy < 0.005: 
            return ""

        print(f"DEBUG: [Energy: {energy:.6f}] [VAD: {bool(timestamps)}] [Engine: {self.engine_type}]")

        if self.engine_type == 'custom':
            # --- CUSTOM CONFORMER RNN-T INFERENCE ---
            with torch.no_grad():
                features = waveform.to(self.device)
                enc_out = self.model.get_encoder_out(features)
                dec_out = self.decoder.decode(enc_out[0])
                
                # Convert tokens to text
                tokens = [self.vocab[i] for i in dec_out]
                text = "".join(tokens).replace(" ", " ").strip()
                
                # Remove language tokens from output
                lang_tokens = ["<hi>", "<mr>", "<en>", "<unk>", "<blank>"]
                for t in lang_tokens:
                    text = text.replace(t, "")
                
                return text.strip()
        else:
            # --- WHISPER INFERENCE ---
            # Audio normalization for Whisper
            audio_norm = (audio_data - np.mean(audio_data)) / (np.std(audio_data) + 1e-6)
            
            input_features = self.processor(
                audio_norm, 
                sampling_rate=16000, 
                return_tensors="pt"
            ).input_features.to(self.device)
            
            forced_decoder_ids = self.processor.get_decoder_prompt_ids(language=lang, task="transcribe")

            with torch.no_grad():
                predicted_ids = self.model.generate(
                    input_features, 
                    forced_decoder_ids=forced_decoder_ids,
                    max_new_tokens=64,
                    no_repeat_ngram_size=3,
                    condition_on_prev_tokens=False,
                    suppress_tokens=[1, 2, 7, 8, 9, 10], 
                    no_speech_threshold=0.6,
                )
            
            transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            return transcription.strip()

engine = STTEngine()

@app.websocket("/ws/transcribe/{lang}")
async def websocket_endpoint(websocket: WebSocket, lang: str):
    await websocket.accept()
    try:
        engine.load_model(lang)
    except Exception as e:
        await websocket.send_text(json.dumps({"error": str(e)}))
        await websocket.close()
        return

    print(f"WebSocket connected for {lang}")
    audio_buffer = np.array([], dtype=np.float32)
    sample_rate = 16000
    try:
        while True:
            # Receive audio bytes (expecting float32 PCM at 16kHz)
            data = await websocket.receive_bytes()
            chunk = np.frombuffer(data, dtype=np.float32)
            audio_buffer = np.concatenate([audio_buffer, chunk])
            
            # Run inference every 3 seconds of audio for better Whisper context
            if len(audio_buffer) >= sample_rate * 3:
                text = engine.transcribe(audio_buffer, lang=lang)
                if text.strip():
                    logging.info(f"[{lang}] {text}")
                    await websocket.send_text(json.dumps({
                        "text": text,
                        "lang": lang
                    }))
                
                # Keep 1 second of overlap for context
                audio_buffer = audio_buffer[-sample_rate:]
    except WebSocketDisconnect:
        print(f"WebSocket disconnected for {lang}")
    except Exception as e:
        print(f"Error in websocket: {e}")

# Serve the web interface
WEB_DIR = os.path.join(os.path.dirname(__file__), "web")
os.makedirs(WEB_DIR, exist_ok=True)

@app.get("/")
async def get_ui():
    with open(os.path.join(WEB_DIR, "index.html"), "r") as f:
        return HTMLResponse(content=f.read())

app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

if __name__ == "__main__":
    # Pre-load the model to avoid delay on first user interaction
    print("Pre-loading Whisper model for faster response...")
    engine.load_model("hindi") # Load hindi as default
    uvicorn.run(app, host="0.0.0.0", port=8000)
