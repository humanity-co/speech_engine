import torch
import torchaudio
import argparse
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_modules.audio_processing import AudioPreprocessor
from acoustic_model.rnnt import MultilingualConformerRNNT
from decoder.beam_search import BeamSearchDecoder

def test_single_file(model_path, audio_path, vocab_path, lang_token="<hi>"):
    # 1. Load Vocabulary
    if not os.path.exists(vocab_path):
        print(f"Error: Vocab file not found at {vocab_path}")
        return

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = [line.strip() for line in f]
    
    print(f"Loaded vocabulary with {len(vocab)} tokens.")

    # 2. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 3. Load Model
    print(f"Loading model from {model_path}...")
    model = MultilingualConformerRNNT(vocab_size=len(vocab))
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except Exception as e:
        print(f"Error loading model state dict: {e}")
        return
    model.to(device)
    model.eval()

    # 4. Initialize Decoder
    decoder = BeamSearchDecoder(model, vocab, blank_id=0)

    # 5. Process Audio
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found at {audio_path}")
        return

    preprocessor = AudioPreprocessor()
    waveform = preprocessor.process(file_path=audio_path)
    features = waveform.to(device)

    # 6. Run Inference
    print("Running inference...")
    with torch.no_grad():
        # Get encoder output
        # Based on evaluate.py, we call get_encoder_out
        enc_out = model.get_encoder_out(features)
        
        # Decode using BeamSearchDecoder
        # Pass the first item in the batch
        dec_out = decoder.decode(enc_out[0])
        
        # Convert tokens to text
        pred_tokens = [vocab[i] for i in dec_out]
        pred_text = "".join(pred_tokens).replace(" ", " ").strip()
        
        # Remove language token for clean output
        clean_text = pred_text.replace(lang_token, "").strip()

    print("\n" + "="*30)
    print(f"AUDIO FILE: {os.path.basename(audio_path)}")
    print(f"TRANSCRIPT: {clean_text}")
    print("="*30 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Conformer RNN-T model on a single file.")
    parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--audio", type=str, required=True, help="Path to audio file (.wav)")
    parser.add_argument("--vocab", type=str, default="data_modules/vocab.txt", help="Path to vocab file")
    parser.add_argument("--lang", type=str, default="<hi>", help="Language token (e.g., <hi>, <mr>)")
    
    args = parser.parse_args()
    
    test_single_file(args.model, args.audio, args.vocab, args.lang)
