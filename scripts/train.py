import torch
import torchaudio
from torch.utils.data import DataLoader
import torch.optim as optim
import argparse
import os
from tqdm import tqdm

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_modules.feature_extraction import FeatureExtractor
from data_modules.data_augmentation import SpecAugment
from acoustic_model.rnnt import MultilingualConformerRNNT
from training.data_loader import SpeechDataset, collate_fn

def train(args):
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Training on device: {device}")
    
    # Load vocabulary
    with open(args.vocab_path, "r", encoding="utf-8") as f:
        vocab = [line.strip() for line in f]
    vocab_size = len(vocab)
    print(f"Vocabulary size: {vocab_size}")

    # Initialize Modules
    extractor = FeatureExtractor(sample_rate=16000)
    spec_augment = SpecAugment() if args.augment else None
    
    # Dataset and DataLoader
    train_dataset = SpeechDataset(args.train_manifest, args.vocab_path)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=4
    )

    # Model
    model = MultilingualConformerRNNT(vocab_size=vocab_size).to(device)
    
    # Loss Function (RNN-T Loss from torchaudio)
    criterion = torchaudio.transforms.RNNTLoss(blank=0)
    
    # Optimizer & Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-6)
    
    # MIXED PRECISION & ACCUMULATION SETUP
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    accumulation_steps = args.accum_iter
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # RESUME LOGIC
    start_epoch = 1
    if args.resume:
        if os.path.exists(args.resume):
            print(f"Resuming from checkpoint: {args.resume}")
            model.load_state_dict(torch.load(args.resume, map_location=device))
            
            # Heuristic: extract epoch from filename (e.g., conformer_rnnt_epoch_4.pt)
            import re
            match = re.search(r'epoch_(\d+)', args.resume)
            if match:
                start_epoch = int(match.group(1)) + 1
                print(f"Resuming training starting from Epoch {start_epoch}")
        else:
            print(f"Warning: Resume checkpoint {args.resume} not found. Starting from scratch.")
    
    # Training Loop
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch_idx, (features, feat_lengths, targets, target_lengths) in enumerate(progress_bar):
            features, targets = features.to(device), targets.to(device)
            feat_lengths, target_lengths = feat_lengths.to(device), target_lengths.to(device)
            
            # Apply Augmentation
            # NOTE: SpecAugment is for Spectrograms. 
            # For raw waveform Wav2Vec2, we should use Gain/Noise or nothing.
            # Disabling SpecAugment here as it mangles raw audio.
            if spec_augment:
                # Simple Gaussian Noise as a safe alternative for raw audio
                features = features + 0.005 * torch.randn_like(features)
            
            # Autocast for Mixed Precision (FP16/BF16)
            with torch.amp.autocast(device_type=device.type if device.type != 'mps' else 'cpu', enabled=(scaler is not None)):
                # Forward pass
                logits = model(features, feat_lengths, targets, target_lengths)
                log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
                
                # Wav2Vec2 has a fixed downsampling of 320
                # We must scale the input lengths accordingly for the loss function
                feat_lengths_subsampled = (feat_lengths // 320).int()
                
                # Ensure subsampled length matches log_probs time dimension (index 1)
                # Sometimes there's a +/- 1 difference due to padding/striding
                max_time = log_probs.size(1)
                feat_lengths_subsampled = torch.clamp(feat_lengths_subsampled, max=max_time)
                
                loss = criterion(log_probs, targets.int(), feat_lengths_subsampled, target_lengths.int())
                # Normalize loss for accumulation
                loss = loss / accumulation_steps
            
            # Backward pass with scaler
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Gradient Accumulation Step
            if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                if scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()
                
                optimizer.zero_grad()
            
            total_loss += loss.item() * accumulation_steps
            progress_bar.set_postfix({'loss': f"{(loss.item() * accumulation_steps):.4f}"})
            
        print(f"Epoch {epoch} finished. Average Loss: {total_loss / len(train_loader):.4f}")
        
        # Save checkpoint
        checkpoint_path = os.path.join(args.save_dir, f"conformer_rnnt_epoch_{epoch}.pt")
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Model saved to {checkpoint_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Multilingual STT Model")
    parser.add_argument("--train_manifest", type=str, required=True, help="Path to training CSV maxifest")
    parser.add_argument("--vocab_path", type=str, required=True, help="Path to vocabulary file")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save models")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--augment", action="store_true", help="Apply SpecAugment")
    parser.add_argument("--accum_iter", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt file to resume from")
    
    args = parser.parse_args()
    train(args)
