#!/bin/bash

# Configuration
MODEL="conformer_rnnt_epoch_30.pt"
AUDIO="mrt_02436_00942179917.wav"
VOCAB="data_modules/vocab.txt"
LANG="<mr>"

# Run Test
python3 scripts/test_single_file.py \
    --model "$MODEL" \
    --audio "$AUDIO" \
    --vocab "$VOCAB" \
    --lang "$LANG"
