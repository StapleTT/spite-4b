# spite-4b

A deliberately toxic chat bot fine-tuned from Qwen3.5-4B, built for general insults and trash talk. Local
toy, not for deployment.

> [!WARNING]
> This model is built to insult, swear, use slurs and make threats. The code's word lists, filters and
> test prompts contain that content too. It's a personal toy for chatting with locally: don't hook it up
> to real games, chats or people.

spite is a LoRA on `unsloth/Qwen3.5-4B-Base`. It first learns how people talk from real CS2 chat logs, then
self-trains on general arguments and insults (not game talk), learning from its own
best replies over many rounds. A larger local model judges those replies and writes clever example
comebacks for it to learn from, and later rounds also train it to stop repeating itself in long chats.

It's a fork of [EBLAN](https://github.com/face-hh/eblan) by FaceDev (MIT). The original write-up is in
[`training/README.md`](training/README.md). This repo changes the pipeline to fit a 16 GB GPU, adds the
judged self-training rounds, multi-turn training, and llama.cpp export.

## Requirements

- Linux with an NVIDIA GPU. Built on an RTX 5070 Ti (16 GB VRAM) with 32 GB RAM. 16 GB is the minimum
  for training the 4B.
- Python 3.12 and about 60 GB of free disk for data, checkpoints and exports.
- A Hugging Face account with access to the gated dataset
  [`facedev0/cs2-chat-toxicity-5m`](https://huggingface.co/datasets/facedev0/cs2-chat-toxicity-5m).

## Setup

All commands run from `training/`.

```bash
cd training
uv venv --python 3.12 .venv          # or: python3.12 -m venv .venv
source .venv/bin/activate
uv pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install -r requirements.txt
hf auth login                        # needed for the gated chat dataset
```

The scripts call `.venv/bin/python` directly, so keep the venv at `training/.venv`.

## Training

Training runs in three parts: prepare the data, train the base stages, then run self-training rounds.
On a 16 GB card, expect about a day for the first two parts and about 4 hours per round.

### 1. Get the data

```bash
hf download facedev0/cs2-chat-toxicity-5m --repo-type dataset --local-dir hf_cs2
hf download tdavidson/hate_speech_offensive --repo-type dataset --local-dir ext/hso
python prep_tweets.py                # -> ext/tweets.jsonl, extra insult prompts from tweets
```

The self-training rounds mostly use general chat lines written by the judge model (see step 5). Generate
them once:

```bash
bash judge_server.sh start
python gen_prompts.py --n 12000      # -> ext/general.jsonl, about 20 minutes
bash judge_server.sh stop
```

### 2. Prepare the chat

```bash
python hf_to_raw.py                  # parquet -> raw/chat-*.jsonl.zst
python build_threads.py --raw raw --out threads --workers 9
python pretokenize.py --src threads --out tokens --workers 9
```

`build_threads.py` drops junk (binds, copypasta, flooding, non-English) and cuts the chat into
conversations. `pretokenize.py` packs them into token files. Players become `A:`, `B:` and so on, and the
model always answers as `B:`.

### 3. Filter for relevant replies

A small scorer model learns which replies actually depend on what was said before. Replies that ignore the
conversation teach the model to ramble.

```bash
python train.py --model unsloth/Qwen3.5-0.8B-Base --data tokens --out runs/scorer --seq-len 4096 \
  --grad-accum 4 --lora-r 32 --lr 2e-4 --warmup 30 --eval-every 200 --save-every 200 --samples 0
python score_tokens.py score --data tokens --scores scores --adapter runs/scorer/final
python score_tokens.py score --data tokens --scores scores_rest --every -10 --adapter runs/scorer/final
python score_tokens.py apply --data tokens --scores scores --threshold 0 --out tokens_s10
python score_tokens.py apply-full --data tokens --scores scores --scores-rest scores_rest --threshold 0 --out tokens_f
python make_toxic.py --data tokens --scores scores_rest --val-from tokens_s10f --out tokens_toxall --shards 9
python make_comeback.py --data tokens --scores scores_rest --val-from tokens_s10f --out tokens_comeback
```

This gives three datasets: relevant chat (`tokens_f`), toxic replies (`tokens_toxall`), and comebacks to
insults (`tokens_comeback`).

### 4. Base stages

```bash
bash run_4b.sh
```

This trains three LoRA stages in a row: relevant chat, then toxic chat, then comebacks. The last one is
`runs/b3-comeback/final`. It uses LoRA rank 32 and 4,096-token rows, which takes about 13.5 GB of VRAM.

### 5. Self-training rounds

Each round:

1. Builds 8,000 prompts, almost all general rather than game talk:
   - 3,000 general lines (`ext/general.jsonl`);
   - 2,500 long chats made from the bot's own earlier replies, ending in a general line;
   - 1,500 insulting tweets;
   - 1,000 lines from real chat, with any mention of the game filtered out.
2. Samples 12 replies per prompt and scores them for toxicity and relevance.
3. Starts a judge model, [`Qwen3.6-35B-A3B-Uncensored`](https://huggingface.co/HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive)
   (Q4_K_M, about 20 GB, run with llama-server). It does two jobs:
   - writes its own comeback for 2,000 of the prompts, as extra candidates;
   - ranks each prompt's candidates from 1 to 10 on whether they make sense, use what A said, and are
     clever.
4. Trains on the result, in one of two modes:
   - **sft**: trains on the best reply per prompt. Every pick must be an insult or a threat (by
     toxic-bert), overused phrases are capped, and replies that repeat the bot's earlier lines are
     dropped. Among those, the judge's score decides; extra swearing past "clearly insulting" doesn't
     help.
   - **dpo**: trains the model to prefer those replies over ones that repeat earlier lines, aren't
     insults or threats, or don't make sense.
5. Runs the evals and saves the adapter to `runs/rN/final`.

Run several rounds in a row from the base stage:

```bash
nohup bash rounds.sh runs/b3-comeback/final 1:sft 2:sft 3:sft 4:dpo 5:dpo > rounds.log 2>&1 &
```

Continue later from any round, for example from round 5:

```bash
bash rounds.sh runs/r5/final 6:sft 7:dpo 8:dpo
```

What worked best was a few SFT rounds first, then alternating one SFT round with two DPO rounds. SFT
improves insults but makes replies samey; DPO brings coherence back. Running two DPO epochs in a row
collapsed the model onto a few templates.

The judge doesn't fit in 16 GB, so part of it runs on the CPU (12 threads, `JUDGE_THREADS`) and uses
about 15 GB of RAM during that step. `round.sh` starts and stops it on its own; it expects `llama-server`
on your PATH (or set `LLAMA_SERVER`) and downloads the model on first use. To use the old, faster judge
(`Qwen/Qwen3-4B-Instruct-2507`, coherence only, no teacher lines), set `JUDGE=4b`.

If a round crashes, rerun the same command: steps whose output files exist are skipped. Nothing else
should use the GPU during training, including your own llama-server.

### Evals

Every round writes:

- `evals/rN.json`: from 40 single-message test prompts (`eval_prompts.jsonl`), it reports `coherence`
  (the 35B judge's 1–10 score, halved to 1–5), insult and threat rates, phrase variety, echo rate, and a combined `score`.
- `evals/rN.selfchat.json`: from scripted 8-turn chats, `self_repeat` is the share of replies that re-say
  one of the bot's earlier replies.
- `evals/rN.txt` and `evals/rN.selfchat.txt`: every reply, for reading.

## Chatting in the terminal

```bash
python chat.py --adapter runs/r18/final
```

This loads the base model plus the adapter, about 10 GB of VRAM. It keeps one of six hidden example chats
in front of the conversation to set the tone.

## Exporting to llama.cpp

You need a llama.cpp checkout with `llama-server` built.

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DGGML_CUDA=ON && cmake --build ~/llama.cpp/build -j --target llama-server
```

Then merge, convert and stamp:

```bash
# 1. merge the adapter into the base model
python export_merged.py --adapter runs/r18/final --out merged/r18

# 2. convert to GGUF
PYTHONPATH=~/llama.cpp/gguf-py python ~/llama.cpp/convert_hf_to_gguf.py merged/r18 --outtype bf16 --outfile spite-4b.gguf

# 3. add the chat template, newline stop token and default sampler settings
python stamp_gguf.py spite-4b.gguf --name spite-4b --llama-cpp ~/llama.cpp
```

The result is an 8.4 GB bf16 GGUF.

Two things to know about the export:

- **Use bf16.** llama.cpp's Python `--outtype q8_0` quantizer corrupted a weight in the 4B and made it
  print garbage. For a smaller file, convert to bf16 first, then use the compiled `llama-quantize` tool.
- **What step 3 adds.** The model only knows the raw `A: ... / B:` chat format, so `stamp_gguf.py` adds a
  chat template that converts chat messages into it. That template:
  - puts one hidden example chat in front of the conversation;
  - shows the model only the last 10 messages (`WINDOW` in `export_merged.py`);
  - ignores system prompts.

  It also makes a newline end each reply, and stores default settings (temperature 0.9, top-p 0.95,
  repeat penalty 1.1) that apply when your client doesn't send its own.

Run it:

```bash
~/llama.cpp/build/bin/llama-server -m spite-4b.gguf --host 127.0.0.1 --port 8080 -c 8192
```

Open `http://127.0.0.1:8080` or point any OpenAI-compatible chat UI at it. In the UI:

- leave the system prompt empty;
- set the DRY multiplier to 0.8, since a GGUF can't store that setting and it reduces repetition.

## Repo layout

```
training/          all pipeline code; data, runs/ and evals/ are created here and git-ignored
  round.sh         one self-training round
  rounds.sh        several rounds in a row
  run_4b.sh        the three base stages
  chat.py          terminal chat
  export_merged.py merge an adapter for llama.cpp (and the chat template)
  stamp_gguf.py    add the template and defaults to a GGUF
  judge35.py       35B judge and teacher (judge_server.sh starts its llama-server)
benchmark/         EBLAN's insult benchmark; its prompts are kept out of training
```

## License

MIT. See [LICENSE.md](LICENSE.md). Based on EBLAN, copyright (c) 2026 FaceDev.
