#!/usr/bin/env bash
# One round (SFT distillation, or DPO=1 for coherence DPO): fresh prompts (self-chat + multi-turn chat + tweets) -> sample -> judge coherence -> select -> train -> eval.
#   bash round.sh <round number> <init adapter dir> [extra train.py args...]
# Env: MODEL (default Qwen3.5-4B-Base), BATCH (sampling batch, default 64 for 16 GB), DPO=1.
# Steps whose output file already exists are skipped, so rerunning resumes a crashed round.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=$1; INIT=$2; shift 2
P=.venv/bin/python; M=${MODEL:-unsloth/Qwen3.5-4B-Base}

[ -f prompts_r$N.jsonl ] || {
  $P mine_prompts.py --threads threads --shards 0-8 --n-prompts 9000 --max-ctx 9 --seed $((N + 10)) \
    --exclude ../benchmark/insults.jsonl --out prompts_chat_r$N.jsonl --prefix r$N
  # long chats with the bot's own past replies as earlier B lines (from the 5 newest rounds' picks);
  # the first round has no past picks, so it uses only real chat and tweets
  PIECES=$(ls -t winners_r*.jsonl pairs_r*.jsonl 2>/dev/null | head -5 || true)
  if [ -n "$PIECES" ]; then
    $P make_selfchat.py --finals prompts_chat_r$N.jsonl --pieces $PIECES --seed $N --out selfchat_r$N.jsonl
    SRC="--source selfchat=selfchat_r$N.jsonl:2500 --source chat=prompts_chat_r$N.jsonl:3500"
  else
    SRC="--source chat=prompts_chat_r$N.jsonl:6000"
  fi
  $P build_prompts.py $SRC --source tweets=ext/tweets.jsonl:2000 --seed $((N + 10)) --ban ../benchmark/insults.jsonl --out prompts_r$N.jsonl
}
[ -f raw_r$N.jsonl ] || $P sample.py --model $M --prompts prompts_r$N.jsonl --adapter $INIT --n 12 --temperature 1.0 --batch ${BATCH:-64} --score --out raw_r$N.jsonl
[ -f raw_r${N}_j.jsonl ] || $P judge.py raw_r$N.jsonl --out raw_r${N}_j.jsonl --top 6
if [ "${DPO:-0}" = 1 ]; then  # DPO=1: prefer coherent winners over incoherent candidates (on-policy pairs)
  $P make_coh_pairs.py raw_r${N}_j.jsonl --out pairs_r$N.jsonl
  rm -rf runs/r$N
  $P dpo.py --model $M --pairs pairs_r$N.jsonl --adapter $INIT --out runs/r$N/final --epochs 1 --lr 1e-5 --beta 0.2 --sft-w 0.5 --bs 8 "$@"
else
  rm -rf tokens_r$N
  $P select_winners.py raw_r${N}_j.jsonl --ref prompts_r$N.jsonl --out-jsonl winners_r$N.jsonl --tokens-out tokens_r$N \
    --val-from tokens_comeback --tokenizer $M --budget 0.02 0.01 0.006
  # mix in one shard of real human comebacks so self-distillation doesn't collapse onto a few templates
  SH=$(printf %05d $((N % 9))); cp tokens_comeback/train-$SH.bin tokens_r$N/train-00001.bin; cp tokens_comeback/train-$SH.idx tokens_r$N/train-00001.idx
  rm -rf runs/r$N
  $P train.py --model $M --seq-len 4096 --lora-r 32 --samples 0 --data tokens_r$N --out runs/r$N --init-adapter $INIT \
    --freeze-mlp --lr 1e-4 --grad-accum 1 --warmup 10 --eval-every 1000 --save-every 1000 "$@"
fi
$P eval.py --model $M --adapter runs/r$N/final --name r$N
$P selfchat_eval.py --model $M --adapter runs/r$N/final --name r$N
