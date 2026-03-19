#!/bin/bash

# Script to train a 4-gram KenLM language model
# Requires KenLM toolkit to be built and available in path

input_text=$1
output_arpa=$2
output_binary=$3

if [ -z "$input_text" ] || [ -z "$output_arpa" ] || [ -z "$output_binary" ]; then
    echo "Usage: ./train_lm.sh <input_text_file> <output_arpa_file> <output_binary_file>"
    exit 1
fi

echo "Training 4-gram Language Model..."
# Count n-grams, applying discount/pruning if needed
# --prune 0 1 1 1 means keep all 1-grams, prune 2-grams, 3-grams, 4-grams that appear only once
lmplz -o 4 --prune 0 1 1 1 < "$input_text" > "$output_arpa"

echo "Binarizing Language Model for faster loading..."
build_binary -s trie -q 8 -b 8 "$output_arpa" "$output_binary"

echo "Done! Model saved to $output_binary"
