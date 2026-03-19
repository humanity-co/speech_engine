# STT Inference Engine Documentation

This documentation explains how to run the Speech-to-Text inference engine using the custom-trained Conformer RNN-T models.

## Inference Server (Web UI)

The main inference server provides a web-based interface for real-time transcription. It is optimized for the custom Hindi and Marathi models you have trained.

### How to Run
```bash
python3 inference/server.py
```
By default, the server will:
1.  Check for the existence of `conformer_rnnt_epoch_50.pt` in the root directory.
2.  If found, it will use this custom engine for **Hindi** and **Marathi**.
3.  For other languages (or if the custom model is missing), it will fallback to `openai/whisper-small`.

### Features
- **Real-time Streaming**: Transcription updates as you speak.
- **Anti-Hallucination**: Implements strict VAD and energy thresholds to prevent the engine from describing background noise.
- **Multilingual Support**: Supports both custom local models and industry-standard pretrained models.

---

## High-End CLI Script

For command-line enthusiasts or batch testing, use the `high_end_stt.py` script.

### How to Run
```bash
# Use auto-detected custom model
python3 inference/high_end_stt.py --lang hindi

# Explicitly specify a checkpoint
python3 inference/high_end_stt.py --lang marathi --checkpoint conformer_rnnt_epoch_50.pt
```

---

## Troubleshooting

### "Engine is not giving text"
- **Check Microphone**: Ensure your microphone is active and not muted.
- **VAD Threshold**: If the environment is very noisy, the VAD might filter out speech. You can adjust the `threshold` in `STTEngine.transcribe`.
- **Checkpoint Location**: Ensure the `.pt` file is in the project root or specify the path explicitly.

### "Hallucinations in Transcription"
- We have implemented a new energy threshold (`energy < 0.005`) and improved VAD logic in `server.py` to significantly reduce noise descriptions like "[Music]" or "[Drumming]".
