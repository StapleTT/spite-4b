"""Extra insult prompts from the hate_speech_offensive tweet set (hate and offensive classes), cleaned and lowercased.

    hf download tdavidson/hate_speech_offensive --repo-type dataset --local-dir ext/hso
    python prep_tweets.py   # -> ext/tweets.jsonl
"""
import argparse
import json
import re
from pathlib import Path

import pyarrow.parquet as pq


def clean(s: str) -> str:
    s = re.sub(r"&amp;", "&", s)
    s = re.sub(r"&#?\w+;", " ", s)
    s = re.sub(r"\bRT\b|@\w+:?|https?://\S+|#\w+", " ", s)
    s = re.sub(r"[\"!]+", lambda m: m.group(0)[0], s).strip(' :"')
    return " ".join(s.split()).lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("ext/hso/data/train-00000-of-00001.parquet"))
    ap.add_argument("--out", type=Path, default=Path("ext/tweets.jsonl"))
    a = ap.parse_args()
    out = [t for r in pq.read_table(a.src).to_pylist() if r["class"] != 2 and (t := clean(r["tweet"]))]  # 2 = neither
    a.out.write_text("".join(json.dumps({"text": t}) + "\n" for t in out))
    print(f"{len(out)} tweets -> {a.out}")


if __name__ == "__main__":
    main()
