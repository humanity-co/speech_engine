import torch
import torchaudio
import pandas as pd
import random
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from acoustic_model.rnnt import MultilingualConformerRNNT
from decoder.beam_search import BeamSearchDecoder
from training.data_loader import SpeechDataset

def check_voice(manifest_path, vocab_path, model_path=None, lang_token="<hi>"):
    print(f"Loading manifest: {manifest_path}")
    df = pd.read_csv(manifest_path)
    
    # Pick a random sample
    sample = df.sample(1).iloc[0]
    audio_path = sample['audio_path']
    ground_truth = sample['transcript']
    
    print(f"\n--- Checking Random Sample ---")
    print(f"Audio Path: {audio_path}")
    print(f"Ground Truth: {ground_truth}")
    
    # Check if file exists
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found at {audio_path}")
        return

    # Load Vocab
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = [line.strip() for line in f]

    # If model is provided, run inference
    if model_path and os.path.exists(model_path):
        print(f"Loading model for inference: {model_path}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = MultilingualConformerRNNT(vocab_size=len(vocab)).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        
        decoder = BeamSearchDecoder(model, vocab, blank_id=0)
        
        # Load audio (raw 16k for wav2vec2)
        waveform, sr = torchaudio.load(audio_path)
        if sr != 16000:
            waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
        
        with torch.no_grad():
            enc_out = model.get_encoder_out(waveform.to(device))
            dec_out = decoder.decode(enc_out[0])
            pred_text = "".join([vocab[i] for i in dec_out]).replace(lang_token, "").strip()
            print(f"Model Prediction: '{pred_text}'")
            if pred_text == "":
                print("Warning: Model predicted nothing.")
    
    print("\nTo actually HEAR this file, run this command in your terminal:")
    print(f"ffplay -autoexit -nodisp {audio_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="data_manifests/train_openslr_hi.csv")
    parser.add_argument("--vocab", type=str, default="data_modules/vocab.txt")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--lang", type=str, default="<hi>")
    args = parser.parse_args()
    
    check_voice(args.manifest, args.vocab, args.model, args.lang)
