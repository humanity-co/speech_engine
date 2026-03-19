import os
import argparse
import pandas as pd

def normalize_text(text):
    """Basic text normalization: lowercase, remove punctuation."""
    import re
    text = str(text).lower()
    # Retain Devanagari block, alphanumeric, and spaces
    text = re.sub(r'[^\u0900-\u097F\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def parse_common_voice(manifest_path, lang_code, output_path):
    """Parse a Mozilla Common Voice TSV."""
    if not os.path.exists(manifest_path):
        print(f"Skipping {manifest_path}, does not exist.")
        return
    
    df = pd.read_csv(manifest_path, sep='\t')
    
    out_data = []
    base_dir = os.path.dirname(manifest_path)
    clips_dir = os.path.join(base_dir, 'clips')
    
    for _, row in df.iterrows():
        audio_file = os.path.join(clips_dir, row.get('path', ''))
        # Ensure we just have filename if they only provided filename in path
        if not os.path.exists(audio_file):
            audio_file = os.path.join(clips_dir, row.get('path', '') + '.mp3')
            
        sentence = normalize_text(row.get('sentence', ''))
        if sentence and os.path.exists(audio_file):
            out_data.append({
                'audio_path': audio_file,
                'transcript': f"<{lang_code}> {sentence}"
            })

    out_df = pd.DataFrame(out_data)
    out_df.to_csv(output_path, index=False)
    print(f"Processed {len(out_df)} examples from {manifest_path} to {output_path}")

def parse_openslr(dataset_dir, lang_code, output_path):
    """Parse extracted OpenSLR directories."""
    if not os.path.exists(dataset_dir):
        print(f"Skipping {dataset_dir}, does not exist.")
        return
        
    out_data = []
    
    # Heuristics to find transcription files in different OpenSLR variants
    # SLR103 (Hindi_train) usually has a transcription text file where each line is: audio_id text
    # SLR64 (Marathi mr_in_female) usually has a line_index.tsv
    
    transcriptions = {}
    
    # 1. Search for transcriptions
    for root, _, files in os.walk(dataset_dir):
        for file in files:
            if file.endswith('.txt') or file.endswith('.tsv') or file == 'transcription':
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        for line in f:
                            parts = line.strip().split('\t')
                            if len(parts) < 2:
                                # Fallback to space split for txt
                                parts = line.strip().split(' ', 1)
                                
                            if len(parts) >= 2:
                                audio_id = parts[0].replace('.wav', '')
                                text = parts[1]
                                transcriptions[audio_id] = text
                except Exception as e:
                    print(f"Warning: Could not parse {file_path}: {e}")

    # 2. Search for all .wav files and map them
    found_count = 0
    missing_count = 0
    for root, _, files in os.walk(dataset_dir):
        for file in files:
            if file.endswith('.wav'):
                audio_id = file.replace('.wav', '')
                audio_path = os.path.join(root, file)
                
                # Try exact match, or fallback to variations sometimes found in OpenSLR
                text = transcriptions.get(audio_id) or transcriptions.get(file)
                
                if text:
                    sentence = normalize_text(text)
                    if sentence:
                        out_data.append({
                            'audio_path': audio_path,
                            'transcript': f"<{lang_code}> {sentence}"
                        })
                        found_count += 1
                else:
                    missing_count += 1
                    
    print(f"Matched {found_count} audio files to transcripts. Unmatched: {missing_count}")
        
    if out_data:
        out_df = pd.DataFrame(out_data)
        out_df.to_csv(output_path, index=False)
        print(f"Saved {len(out_df)} OpenSLR combined examples to {output_path}")
    else:
        print(f"No valid examples parsed for {dataset_dir}")

def main():
    parser = argparse.ArgumentParser(description="Prepare dataset manifests")
    parser.add_argument('--cv_mr_csv', type=str, help='Path to Marathi CommonVoice TSV')
    parser.add_argument('--cv_hi_csv', type=str, help='Path to Hindi CommonVoice TSV')
    parser.add_argument('--cv_en_csv', type=str, help='Path to English CommonVoice TSV')
    parser.add_argument('--openslr_hi_dir', type=str, help='Path to extracted OpenSLR Hindi directory')
    parser.add_argument('--openslr_mr_dir', type=str, help='Path to extracted OpenSLR Marathi directory')
    parser.add_argument('--output_dir', type=str, default='data_manifests')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.cv_mr_csv:
        parse_common_voice(args.cv_mr_csv, 'mr', os.path.join(args.output_dir, 'train_cv_mr.csv'))
    
    if args.cv_hi_csv:
        parse_common_voice(args.cv_hi_csv, 'hi', os.path.join(args.output_dir, 'train_cv_hi.csv'))
        
    if args.cv_en_csv:
        parse_common_voice(args.cv_en_csv, 'en', os.path.join(args.output_dir, 'train_cv_en.csv'))
        
    if args.openslr_hi_dir:
        parse_openslr(args.openslr_hi_dir, 'hi', os.path.join(args.output_dir, 'train_openslr_hi.csv'))
        
    if args.openslr_mr_dir:
        parse_openslr(args.openslr_mr_dir, 'mr', os.path.join(args.output_dir, 'train_openslr_mr.csv'))

    print("Data preparation complete.")

if __name__ == "__main__":
    main()
