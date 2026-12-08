"""Convert facedev0/cs2-chat-toxicity-5m parquet into raw/chat-NNNNN.jsonl.zst for build_threads.py.
"""
import argparse
from pathlib import Path

import orjson
import pyarrow.parquet as pq
import zstandard

TICKRATE = 64  # build_dataset.py measures gaps in ticks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("hf_cs2/data"))
    ap.add_argument("--out", type=Path, default=Path("raw"))
    ap.add_argument("--matches-per-shard", type=int, default=40_000)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    shard, in_shard, kept, zw, fh = 0, 0, 0, None, None
    msg_id = 0
    for f in sorted(args.src.glob("*.parquet")):
        for row in pq.read_table(f).to_pylist():
            if zw is None or in_shard >= args.matches_per_shard:
                if zw:
                    zw.close(); fh.close(); shard += 1
                fh = open(args.out / f"chat-{shard:05d}.jsonl.zst", "wb")
                zw = zstandard.ZstdCompressor(level=6).stream_writer(fh)
                in_shard = 0
            in_shard += 1
            m = int(row["id"].lstrip("m"))
            for t in row["turns"]:
                msg_id += 1
                kept += 1
                rec = {"m": m, "s": t["speaker"], "t": t["text"], "id": msg_id,
                       "tick": None if t["sec"] is None else int(t["sec"] * TICKRATE),
                       "r": None if t["round"] is None else int(t["round"])}
                zw.write(orjson.dumps(rec) + b"\n")
    zw.close(); fh.close()
    print(f"{shard + 1} shards, {kept:,} lines")


if __name__ == "__main__":
    main()
