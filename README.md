# Multilingual Speech-to-Text Engine (Marathi, Hindi, English)

A state-of-the-art, custom-built Speech Recognition Engine using a Conformer-based Recurrent Neural Network Transducer (RNN-T) architecture.

Features
- **Multilingual Support**: Unified Acoustic Model natively supporting Marathi (`<mr>`), Hindi (`<hi>`), and English (`<en>`) using language tokens.
- **High-Performance Architecture**: 
  - **Encoder**: Conformer (Convolution-augmented Transformer) for local and global acoustic feature representation.
  - **Decoder**: RNN Transducer (Predictor + Joint Network) eliminating the need for strict alignment during inference.
- **Robustness**: Dynamic SpecAugment (Time & Frequency masking) and Cepstral Mean Normalization applied to Log-Mel spectrograms.
- **Streaming Ready**: Real-time microphone audio processing with Silero VAD (Voice Activity Detection).
- **Language Model**: KenLM 4-gram shallow fusion during beam search decoding for improved grammar and domain adaptation.

## 📁 Architecture Setup

### 1. Data Preparation
- `scripts/prepare_data.py`: Parses Mozilla Common Voice TSVs and extracts text into uniform CSV manifests with Devanagari normalizations and Language ID tokens.
- `datasets/audio_processing.py`: Wraps `SileroVAD` and handles resampling to 16kHz mono audio.
- `datasets/feature_extraction.py`: Converts raw audio to 80-dim Log-Mel Spectrograms, with hooks for MFCC and Kaldi Pitch computation.

### 2. Acoustic Model (`acoustic_model/`)
- `conformer.py`: Implements the core `ConformerBlock` (FeedForward -> Multi-Head Attention -> Convolution -> FeedForward).
- `rnnt.py`: Implements the `PredictionNetwork` (LSTM) and `JointNetwork`. Integrates all pieces into a single `MultilingualConformerRNNT` PyTorch module.

### 3. Decoder & Language Model (`decoder/`, `language_models/`)
- `decoder/beam_search.py`: Core time-synchronous beam search over the RNN-T output grid.
- `language_models/lm_scorer.py`: Interfaces with the `kenlm` library for beam score weighting.
- `scripts/train_lm.sh`: Utility to quickly compile massive text corpora into binary arpa models using `lmplz`.

### 4. Inference (`inference/`)
- `streaming_stt.py`: Opens a continuous non-blocking PyAudio stream, processes chunks through VAD, extracts features, runs the acoustic encoder forward, and yields token streams live on the console.

## 🚀 Installation & Setup

```bash
# 1. Setup virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Optional: Install KenLM for Language Model Support
pip install https://github.com/kpu/kenlm/archive/master.zip
```

##  Training the Engine

### 1. Download Datasets
You can automatically download the OpenSLR datasets for Hindi and Marathi using the download script:
```bash
python scripts/download_datasets.py --download_dir ../datasets/raw --dataset openslr
```

### 2. Format Datasets
Use the `prepare_data.py` script to standardize manifests (especially if you manually downloaded Common Voice):
```bash
python scripts/prepare_data.py --cv_hi_csv ../cv/hi/train.tsv --output_dir data_manifests
```

### 3. Start Training Loop
Begin training the Conformer RNN-T model:
```bash
python scripts/train.py \
    --train_manifest data_manifests/train_hi.csv \
    --vocab_path datasets/vocab.txt \
    --save_dir checkpoints \
    --batch_size 16 \
    --epochs 50 \
    --augment
```

## 🎙️ Inference Application

### Real-Time Streaming Evaluation
```bash
python inference/streaming_stt.py
```
*(Ensure a microphone is connected and authorized. Press Ctrl+C to exit.)*

### Offline Dataset Evaluation (WER / CER)
```bash
python scripts/evaluate.py \
    --model path/to/model.pt \
    --manifest path/to/test.csv \
    --vocab path/to/vocab.txt \
    --lang "<hi>"
```

NOTE 
due to larger in size , can't push .pt files if you need those either train the model or mail at "workmail.devang@gmail.com"
