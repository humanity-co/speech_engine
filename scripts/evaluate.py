import torch
import argparse
import pandas as pd
from jiwer import wer, cer
from tqdm import tqdm
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_modules.audio_processing import AudioPreprocessor
from data_modules.feature_extraction import FeatureExtractor
from acoustic_model.rnnt import MultilingualConformerRNNT
from decoder.beam_search import BeamSearchDecoder

def evaluate(model_path, manifest_path, vocab_path, lang_token="<hi>", sample_size=None):
    print(f"Loading manifest: {manifest_path}")
    df = pd.read_csv(manifest_path)
    
    if sample_size and sample_size < len(df):
        print(f"Sampling {sample_size} examples for faster evaluation...")
        df = df.sample(n=sample_size, random_state=42)
    
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = [line.strip() for line in f]
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
        
    model = MultilingualConformerRNNT(vocab_size=len(vocab))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    decoder = BeamSearchDecoder(model, vocab, blank_id=0)
    preprocessor = AudioPreprocessor()
    extractor = FeatureExtractor()
    
    ground_truths = []
    predictions = []
    
    print("Starting evaluation...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        audio_path = row['audio_path']
        true_text = row['transcript']
        
        # Strip language token from ground truth for fair WER calc
        clean_true = true_text.replace(lang_token, "").strip()
        ground_truths.append(clean_true)
        
        # Process audio (16kHz mono standardization)
        waveform = preprocessor.process(file_path=audio_path)
        
        # Wav2Vec2 expects raw waveform 1D sequence
        features = waveform.to(device) # Shape: (1, time)
        
        # Infer
        with torch.no_grad():
            enc_out = model.get_encoder_out(features)
            dec_out = decoder.decode(enc_out[0])
            pred_tokens = [vocab[i] for i in dec_out]
            pred_text = "".join(pred_tokens).replace(" ", " ").strip()
            
            # Remove generated language token if present
            pred_text = pred_text.replace(lang_token, "").strip()
            predictions.append(pred_text)
            
            # DEBUG PRINTS FOR THE FIRST 5 EXAMPLES
            if len(predictions) <= 5:
                print(f"\n--- DEBUG EXAMPLE {len(predictions)} ---")
                print(f"File: {os.path.basename(audio_path)}")
                print(f"Ground Truth: '{clean_true}'")
                print(f"Prediction  : '{pred_text}'")
                print(f"Raw Tokens  : {dec_out}")
                print("-" * 30)
            
    # Calculate WER and CER
    final_wer = wer(ground_truths, predictions)
    final_cer = cer(ground_truths, predictions)
    
    print(f"\n--- Results for {lang_token} ---")
    print(f"Word Error Rate (WER): {final_wer * 100:.2f}%")
    print(f"Character Error Rate (CER): {final_cer * 100:.2f}%")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--manifest", type=str, required=True, help="Path to test CSV manifest")
    parser.add_argument("--vocab", type=str, required=True, help="Path to vocab file")
    parser.add_argument("--lang", type=str, default="<mr>", help="Language token")
    parser.add_argument("--sample_size", type=int, default=None, help="Number of samples to evaluate on (for speed)")
    args = parser.parse_args()
    
    evaluate(args.model, args.manifest, args.vocab, args.lang, args.sample_size)
