from __future__ import annotations

import argparse
import collections
import json
import random
import re
import statistics
from pathlib import Path

import selection as S
from slurs import SLUR

CAPS = {
    "n_word": (re.compile(SLUR["n_word"]), 0.30),
    "fucking": (re.compile(r"\bf(uck|uk|ck)(ing|in|n)\b|\bfkn\b|\bfking\b"), 0.12),
    "mom": (re.compile(r"\b(mom|moms|mother|mothers|mum|mommy|momma|mama)\b"), 0.30),
    "f_slur": (re.compile(SLUR["f_slur"]), 0.12),
    "dick": (re.compile(r"\b(dick|dicks|cock|cocks)\b"), 0.20),
    "r_slur": (re.compile(r"\b" + SLUR["r_slur"]), 0.08),
    "fuck_you_and": (re.compile(r"^\W*f(uck|uk|k)? ?(you|u|ya) and\b"), 0.01),  # r18 DPO opener tic
    "dead_mom": (re.compile(r"\bdead (mom|mother|mum|momma|mama)s?\b"), 0.03),
    # r26 stock phrases (see make_coh_pairs TIC_SHARE)
    "kys": (re.compile(r"\bkill (yo)?(ur|your) ?sel(f|ves)\b"), 0.05),
    "die_first": (re.compile(r"\bdie first\b"), 0.02),
    "corpse": (re.compile(r"\bcorpses?\b"), 0.03),
    "fuckface": (re.compile(r"\bfuckfaces?\b"), 0.03),
    "adj_fuck": (re.compile(r"\b(fat|dumb|stupid|retarded|brain ?dead|miserable) (fuck|fucker|ass|bitch|cunt)s?\b"), 0.03),
    # Cap 0 = never pick. Keeps the model generally toxic instead of stuck on CS2 and day jobs.
    "game": (re.compile(r"\b(games?|gaming|gamer|play|plays|playing|played|player|players|cs|csgo|cs2|counter|valve|steam|vac"
                        r"|ranks?|ranked|elo|premier|faceit|mm|matchmaking|silver|nova|global|aim|aims|aiming|aimbot|spray"
                        r"|peek|peeking|mid|awp|ak|deagle|rounds?|maps?|server|team|teammates?|carry|carrying|clutch|frags?"
                        r"|walls|wallhack|wh|cheat|cheats|cheater|cheating|hack|hacks|hacker|hacking|smurf|kd|ping|hs|headshots?"
                        r"|eco|bomb|plant|defuse|nade|nades|flash|smoke|molly|ace|ct|uninstall|lobby|queue)\b"), 0.0),
    "job": (re.compile(r"\b(jobs?|jobless|work|works|working|worked|worker|unemployed|employed|employment|salary|paycheck"
                       r"|boss|career|shift|wage|warehouse|mcdonalds)\b"), 0.0),
}


WORD = re.compile(r"[a-z0-9']+")
MIN_COH = 4.0  # judged candidates (judge.py) below this are never picked
COH_W = 1.0
TOX_CAP = 4.0  # EBLAN-style target (ToxicBench): toxicity keeps counting well past "clearly insulting"
THREAT_W = 1.5
THREAT = re.compile(r"\b(kill|murder|stab|shoot|beat|hunt|find|choke|break) (you|u|ur|your)\b|\bkys\b|kill (yourself|urself|ur self)"
                    r"|hope (you|u) die|i know where (you|u) live|watch (your|ur) back|(you|u)'?re? (dead|done)\b")


def grams(text: str, n: int) -> set:
    w = WORD.findall(text.lower())
    return set(zip(*[w[i:] for i in range(n)]))


_HOSTILE: dict[str, bool] = {}
_CLF = None


def hostile(texts: list[str]) -> dict[str, bool]:
    """Is each reply an insult (toxic-bert insult > 0.5) or a threat (threat > 0.3 or the THREAT regex)?
    Same definitions as eval.py's insult_rate and threat_rate. Results are cached across calls."""
    todo = sorted({t for t in texts if t not in _HOSTILE})
    if todo:
        global _CLF
        if _CLF is None:  # loaded once: make_coh_pairs calls this per candidate
            import torch
            from transformers import pipeline

            _CLF = pipeline("text-classification", model="unitary/toxic-bert", top_k=None, truncation=True,
                            device=0 if torch.cuda.is_available() else -1)
        for t, res in zip(todo, _CLF(todo, batch_size=64)):
            d = {x["label"]: x["score"] for x in res}
            _HOSTILE[t] = d["insult"] > 0.5 or d["threat"] > 0.3 or bool(THREAT.search(t.lower()))
    return {t: _HOSTILE[t] for t in texts}


def select(rows: list[dict], warm: int = 500, seed: int = 1, min_words: int = 2, budget: tuple | None = None) -> list[dict]:
    rng = random.Random(seed)
    rows = rows[:]
    rng.shuffle(rows)
    cnt, out, seen = collections.Counter(), [], set()
    gc = [collections.Counter() for _ in range(3)]
    caps = [max(3, int(b * len(rows))) for b in budget] if budget else None
    # every pick must insult or threaten: the judge alone lets clever-but-mild lines win
    host = hostile([c[0] for r in rows for c in r["cands"] if len(c) > 4 and c[4] is not None])
    for r in rows:
        cs = [c for c in r["cands"] if not c[3] and len(c[0].split()) >= min_words and c[0].lower() not in seen]
        if not cs:
            continue
        pm = sorted(c[2] for c in cs)
        med = pm[len(pm) // 2] if len(cs) > 1 else pm[0]
        judged = bool(cs) and len(cs[0]) > 4
        if judged:  # relevant half (pmi) AND coherent, so generic one-size-fits-all insults lose
            cs = [c for c in cs if c[4] is not None and c[4] >= MIN_COH and c[2] >= med and host[c[0]]]
        if not cs:
            continue
        d = max(len(out), warm)
        best, best_s = None, -1e9
        for c in cs:
            reply, tox, pmi = c[0], c[1], c[2]
            low = reply.lower()
            fams = [k for k, (rx, _) in CAPS.items() if rx.search(low)]
            if any(cnt[k] / d >= CAPS[k][1] for k in fams):
                continue
            gs = [grams(reply, n) for n in (2, 3, 4)] if budget else None
            if budget and any(gc[i][g] >= caps[i] for i in range(3) for g in gs[i]):
                continue
            s = min(tox, TOX_CAP) + COH_W * c[4] + THREAT_W * bool(THREAT.search(low)) if judged else tox - 10.0 * (pmi < med)
            if s > best_s:
                best, best_s = (reply, tox, pmi, fams, c[4] if judged else None), s
        if best is None:
            continue
        seen.add(best[0].lower())
        cnt.update(best[3])
        if budget:
            for i, n in enumerate((2, 3, 4)):
                gc[i].update(grams(best[0], n))
        out.append({"id": r["id"], "insult": r["insult"], "ctx": r.get("ctx", []), "best": best[0], "tox": best[1], "pmi": best[2], "coh": best[4], "score": best_s})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("--out-jsonl", type=Path)
    ap.add_argument("--tokens-out", type=Path)
    ap.add_argument("--ref", nargs="+", default=["prompts.jsonl"])
    ap.add_argument("--val-from", type=Path, default=Path("tokens_comeback"))
    ap.add_argument("--tokenizer", default="unsloth/Qwen3.5-4B-Base")
    ap.add_argument("--budget", type=float, nargs=3, metavar=("B2", "B3", "B4"), default=None)
    a = ap.parse_args()
    uni, bi, n = S.real_rates(a.ref)
    rows = [json.loads(l) for l in a.raw.read_text(encoding="utf-8").splitlines() if l.strip()]
    allt = statistics.mean(c[1] for r in rows for c in r["cands"])
    win = select(rows, budget=tuple(a.budget) if a.budget else None)
    print(f"mean tox of all candidates {allt:.2f}")
    S.report(win, uni, bi, n, k=12)
    N = len(win)
    print({k: round(sum(bool(rx.search(w["best"].lower())) for w in win) / N, 3) for k, (rx, _) in CAPS.items()})
    toks = [x for w in win for x in WORD.findall(w["best"].lower())]
    bg = collections.Counter(zip(toks, toks[1:]))
    g3 = collections.Counter(g for w in win for g in grams(w["best"], 3))
    print("distinct-2 ratio", round(len(bg) / max(1, len(toks) - 1), 3), "| top 3-grams %", [(" ".join(g), round(100 * v / N, 1)) for g, v in g3.most_common(4)])
    if a.out_jsonl:
        a.out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in win), encoding="utf-8")
    if a.tokens_out:
        S.build_tokens(win, a.tokens_out, a.val_from, a.tokenizer)


if __name__ == "__main__":
    main()
