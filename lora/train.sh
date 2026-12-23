#!/bin/sh
# Train the grader and tone adapters on Apple Silicon. Needs: python -m venv lora/.venv && lora/.venv/bin/pip install mlx-lm
set -e
cd "$(dirname "$0")"
for t in grader tone; do
  mkdir -p "data/$t"
  cp "data/${t}_train.jsonl" "data/$t/train.jsonl"
  cp "data/${t}_valid.jsonl" "data/$t/valid.jsonl"
  .venv/bin/mlx_lm.lora --model Qwen/Qwen2.5-1.5B-Instruct --train --data "data/$t" --adapter-path "adapters/$t" \
    --iters 300 --batch-size 2 --num-layers 8 --learning-rate 1e-5 --max-seq-length 4096 --grad-checkpoint --steps-per-eval 100
done
