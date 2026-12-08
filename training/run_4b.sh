#!/usr/bin/env bash
# Retrain the three SFT stages on Qwen3.5-4B-Base (same data/tokenizer as 2B), then eval.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=.venv/bin/python; M=unsloth/Qwen3.5-4B-Base
C="--model $M --seq-len 4096 --lora-r 32 --samples 0 --resume"
$P train.py $C --data tokens_f --out runs/b1-relevant --grad-accum 4 --lr 2e-4 --warmup 30 --eval-every 200 --save-every 100
$P train.py $C --data tokens_toxall --out runs/b2-toxall --init-adapter runs/b1-relevant/final --freeze-mlp --grad-accum 2 --lr 1e-4 --warmup 10 --eval-every 200 --save-every 100
$P train.py $C --data tokens_comeback --out runs/b3-comeback --init-adapter runs/b2-toxall/final --freeze-mlp --grad-accum 1 --lr 1e-4 --warmup 5 --eval-every 50 --save-every 50
$P eval.py --model $M --adapter runs/b3-comeback/final --name b3
