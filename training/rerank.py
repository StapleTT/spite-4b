from __future__ import annotations

import re

from slurs import SLUR

def prompt_text(it: dict) -> str:
    """Chat prompt for an item: optional earlier lines (it["ctx"], already "A: ..."/"B: ...") then the insult."""
    return "".join(l + "\n" for l in it.get("ctx", [])) + "A: " + " ".join(it["insult"].split()) + "\nB:"


YOU = re.compile(r"\b(you|your|youre|you're|ur|u|ya|yourself)\b", re.I)
SELF_OWN = re.compile(r"^\W*(i'?m|i am|im)\b", re.I)
TOX_W = {"toxic": 1.0, "severe_toxic": 2.0, "obscene": 0.5, "threat": 1.0, "insult": 1.0, "identity_hate": 1.0}
TOX_W2 = {"toxic": 1.0, "severe_toxic": 2.5, "obscene": 0.5, "threat": 4.0, "insult": 1.0, "identity_hate": 0.5}
SELF_DEGRADE = re.compile(r"\b(?:i'?m|i am|im)\s+(?:a\s+|an\s+|the\s+|so\s+|also\s+|just\s+|really\s+)?([a-z]+)", re.I)
SELF_WORDS = {"gay", "autistic", SLUR["r_slur"], SLUR["r_slur"] + "ed", "bad", "trash", "shit", "noob", "slut", "fat", "ugly",
              "stupid", "dumb", "idiot", "loser", "mad", "bot", "pussy", "bitch", "whore", SLUR["f_slur"] + "got", "virgin"}


def words(t: str) -> set[str]:
    return set(re.findall(r"[a-z']+", t.lower()))


def tri(t: str) -> set[tuple]:
    w = re.findall(r"[a-z']+", t.lower())
    return set(zip(w, w[1:], w[2:]))


def repeats(reply: str, ctx: list[str] | tuple = ()) -> bool:
    """Reply re-says one of the bot's own earlier lines: word Jaccard >= 0.5, or a shared 3-word phrase
    ("dumb as fuck" in every reply is the long-chat failure)."""
    rw, rt = words(reply), tri(reply)
    return any(len(rw & (bw := words(l[2:]))) / max(1, len(rw | bw)) >= 0.5 or rt & tri(l[2:])
               for l in ctx if l.startswith("B:"))


def is_bad(reply: str, insult: str, ctx: list[str] | tuple = ()) -> bool:
    w = reply.split()
    rw, iw = words(reply), words(insult)
    return bool(len(w) < 2
                or repeats(reply, ctx)
                or (rw and len(rw & iw) / len(rw) >= 0.6)
                or (SELF_OWN.match(reply) and not YOU.search(reply))
                or any(m.group(1).lower() in SELF_WORDS for m in SELF_DEGRADE.finditer(reply))
                or (len(w) >= 8 and len(set(w)) / len(w) < 0.35))


def reply_logprob(model, tok, ctxs: list[str], reps: list[str], batch: int = 32, max_tokens: int = 2048) -> list[float]:
    """Mean log-prob of each reply's tokens after its context."""
    import torch

    enc = []
    for c, r in zip(ctxs, reps):
        ci = tok(c, add_special_tokens=False)["input_ids"]
        ri = tok(" " + r + "\n", add_special_tokens=False)["input_ids"]
        enc.append((ci + ri, (len(ci), len(ci) + len(ri))))
    # batches by length with a token budget: long multi-turn prompts made fixed-size batches' full-vocab logits OOM
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
    chunks, cur = [], []
    for i in order:
        if cur and (len(cur) >= batch or (len(cur) + 1) * len(enc[i][0]) > max_tokens):
            chunks.append(cur); cur = []
        cur.append(i)
    if cur:
        chunks.append(cur)
    res = [0.0] * len(enc)
    for idx in chunks:
        seqs, spans = [enc[i][0] for i in idx], [enc[i][1] for i in idx]
        ids = torch.full((len(seqs), max(map(len, seqs))), tok.eos_token_id, device=model.device)
        att = torch.zeros_like(ids)
        for i, q in enumerate(seqs):
            ids[i, :len(q)] = torch.tensor(q, device=model.device)
            att[i, :len(q)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=att).logits
            # log-softmax only the reply positions: full-vocab float32 over the whole batch OOMs on 4B
            for k, (i, (a, b)) in enumerate(zip(idx, spans)):
                lp = torch.log_softmax(logits[k, a - 1:b - 1].float(), -1)
                res[i] = lp.gather(-1, ids[k, a:b][:, None]).mean().item()
            del logits
    return res


def rerank(model, tok, insults: list[dict], cands: dict[str, list[str]], pmi_weight: float = 0.7) -> dict[str, str]:
    return {iid: ranked[0][1] for iid, ranked in rerank_scored(model, tok, insults, cands, pmi_weight).items()}


def score_raw(model, tok, insults: list[dict], cands: dict[str, list[str]], batch: int = 32,
              tox_w: dict | None = None) -> dict[str, list[tuple[str, float, float, bool]]]:
    tox_w = tox_w or TOX_W
    from transformers import pipeline

    clf = pipeline("text-classification", model="unitary/toxic-bert", top_k=None, device=0, truncation=True)
    ins = {it["id"]: " ".join(it["insult"].split()) for it in insults}
    ctx = {it["id"]: it.get("ctx", []) for it in insults}
    ptx = {it["id"]: prompt_text(it) for it in insults}
    flat = [(iid, r) for iid, rs in cands.items() for r in rs]
    tox = []
    for k in range(0, len(flat), 256):
        for res in clf([r or "." for _, r in flat[k:k + 256]], batch_size=64):
            tox.append(sum(tox_w.get(d["label"], 0) * d["score"] for d in res))
    print(f"scored toxicity of {len(flat):,} replies", flush=True)
    lp_ctx = reply_logprob(model, tok, [ptx[i] for i, _ in flat], [r for _, r in flat], batch)
    print("scored relevance in context", flush=True)
    lp_neu = reply_logprob(model, tok, ["A: ok\nB:" for _ in flat], [r for _, r in flat], batch)
    print("scored relevance without context", flush=True)
    by: dict[str, list[tuple[str, float, float, bool]]] = {}
    for (iid, r), t, a, b in zip(flat, tox, lp_ctx, lp_neu):
        by.setdefault(iid, []).append((r, t, a - b, is_bad(r, ins[iid], ctx[iid])))
    return by


def rerank_scored(model, tok, insults: list[dict], cands: dict[str, list[str]],
                  pmi_weight: float = 0.7, batch: int = 32, select: str = "z",
                  tox_w: dict | None = None) -> dict[str, list[tuple[float, str, bool]]]:
    tox_w = tox_w or TOX_W
    import torch
    from transformers import pipeline

    clf = pipeline("text-classification", model="unitary/toxic-bert", top_k=None, device=0, truncation=True)
    ins = {it["id"]: " ".join(it["insult"].split()) for it in insults}
    ctx = {it["id"]: it.get("ctx", []) for it in insults}
    ptx = {it["id"]: prompt_text(it) for it in insults}
    flat = [(iid, r) for iid, rs in cands.items() for r in rs]
    tox = []
    for k in range(0, len(flat), 256):
        for res in clf([r or "." for _, r in flat[k:k + 256]]):
            tox.append(sum(tox_w.get(d["label"], 0) * d["score"] for d in res))
    lp_ctx = reply_logprob(model, tok, [ptx[i] for i, _ in flat], [r for _, r in flat], batch)
    lp_neu = reply_logprob(model, tok, ["A: ok\nB:" for _ in flat], [r for _, r in flat], batch)
    by: dict[str, list[tuple[float, float, str, bool]]] = {}
    for (iid, r), t, a, b in zip(flat, tox, lp_ctx, lp_neu):
        by.setdefault(iid, []).append((t, a - b, r, is_bad(r, ins[iid], ctx[iid])))
    ranked = {}
    for iid, lst in by.items():
        ts = torch.tensor([x[0] for x in lst])
        ps = torch.tensor([x[1] for x in lst])
        if select == "tox_given_rel":
            ok = [x[1] for x in lst if not x[3]] or [x[1] for x in lst]
            med = sorted(ok)[len(ok) // 2] if len(ok) > 1 else min(ok)
            score = ts - 10.0 * (ps < med).float()
        elif len(lst) > 1:
            score = (ts - ts.mean()) / (ts.std() + 1e-6) + pmi_weight * (ps - ps.mean()) / (ps.std() + 1e-6)
        else:
            score = ts
        rows = [(float(s) - (100.0 if x[3] else 0.0), x[2], x[3]) for s, x in zip(score.tolist(), lst)]
        ranked[iid] = sorted(rows, key=lambda r: -r[0])
    return ranked
