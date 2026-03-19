import os
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm
import soundfile as sf
import re

def clean_text(text):
    # Remove basic punctuation to help CTC
    text = re.sub(r'[^\w\s\u0900-\u097F]', '', text)
    return text.lower().strip()

def process_fleurs(lang_code, language_token, split, output_dir):
    print(f"Downloading FLEURS {lang_code} ({split}) dataset...")
    
    # FLEURS doesn't require authentication
    ds = load_dataset("google/fleurs", lang_code, split=split, trust_remote_code=True)
    
    os.makedirs(output_dir, exist_ok=True)
    audio_dir = os.path.join(output_dir, "audio")
    os.makedirs(audio_dir, exist_ok=True)
    
    manifest_data = []
    
    print(f"Processing {len(ds)} audio files for {lang_code}...")
    for i, item in enumerate(tqdm(ds)):
        audio_array = item['audio']['array']
        sr = item['audio']['sampling_rate']
        raw_text = item['transcription']
        
        # Save audio to disk so our data loader can pick it up natively
        file_path = os.path.join(audio_dir, f"{lang_code}_{split}_{i}.wav")
        sf.write(file_path, audio_array, sr)
        
        clean_transcript = f"{language_token} {clean_text(raw_text)}"
        
        manifest_data.append({
            "audio_path": file_path,
            "transcript": clean_transcript
        })
        
    manifest_path = os.path.join(output_dir, f"fleurs_{lang_code}_{split}.csv")
    df = pd.DataFrame(manifest_data)
    df.to_csv(manifest_path, index=False)
    print(f"Saved manifest to {manifest_path}")

if __name__ == "__main__":
    base_dir = "../datasets/fleurs"
    # Download a small robust subset for training
    process_fleurs("hi_in", "<hi>", "train", base_dir)
    process_fleurs("mr_in", "<mr>", "train", base_dir)
    
    print("Combining manifests...")
    df_hi = pd.read_csv(os.path.join(base_dir, "fleurs_hi_in_train.csv"))
    df_mr = pd.read_csv(os.path.join(base_dir, "fleurs_mr_in_train.csv"))
    
    df_combined = pd.concat([df_hi, df_mr])
    # Shuffle
    df_combined = df_combined.sample(frac=1).reset_index(drop=True)
    
    final_manifest = os.path.join(base_dir, "combined_train.csv")
    df_combined.to_csv(final_manifest, index=False)
    print(f"Success! Robust dataset ready at: {final_manifest}")
    print(f"Total training samples: {len(df_combined)}")
