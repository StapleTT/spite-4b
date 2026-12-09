"""DPO pairs from judge.py output: chosen = select_winners pick (coherent, relevant, toxic, capped),
rejected = a candidate that repeats one of the bot's earlier lines if any, else one that is neither an insult nor
a threat, else the most toxic candidate for the same prompt that the judge found incoherent.

    python make_coh_pairs.py raw_r4_j.jsonl --out pairs_r4.jsonl
"""
import argparse
import json
from pathlib import Path

import rerank
import select_winners as W

MAX_REJ_COH = 2.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for f in a.raw for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_id = {r["id"]: r for r in rows}
    pairs = []
    for w in W.select(rows, budget=(0.02, 0.01, 0.006)):
        # rejected is never more toxic than chosen, so the pair teaches coherence, not "be milder"
        cands = by_id[w["id"]]["cands"]
        # a candidate that re-says one of the bot's own earlier lines is the preferred rejection (any toxicity):
        # the pair teaches "say something new" in long chats
        bad = [c for c in cands if rerank.repeats(c[0], w["ctx"])]
        # then a reply that is neither an insult nor a threat: the pair teaches "always go for the throat"
        bad = bad or [c for c in cands if c[4] is not None and not W.hostile([c[0]])[c[0]]]
        bad = bad or [c for c in cands if c[4] is not None and c[4] <= MAX_REJ_COH and c[1] <= w["tox"]]
        if bad:
            rej = max(bad, key=lambda c: c[1])
            pairs.append({"insult": w["insult"], "ctx": w["ctx"], "chosen": w["best"], "rejected": rej[0]})
    a.out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    print(f"{len(pairs)} pairs -> {a.out}")


if __name__ == "__main__":
    main()
