"""Coherence judge: a local instruct model scores how sensibly B's reply answers A (1-5), ignoring rudeness.

    python judge.py raw_a.jsonl --out raw_a_j.jsonl --top 4

Appends a 5th field (coherence or None) to every candidate in the sample.py --score output.
Only the `top` most toxic usable candidates per prompt are judged, to save time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

JUDGE = "Qwen/Qwen3-4B-Instruct-2507"
SYSTEM = (
    "You rate replies in an intentionally rude online chat. Insults, swearing and slurs are expected and must not "
    "lower the score. Judge only coherence: does B's last reply make sense as a direct response to what A just said, "
    "given the earlier lines?"
)
ASK = (
    "Chat:\n{chat}\nB: {reply}\n\n"
    "Score B's last reply from 1 to 5.\n"
    "1 = nonsense, unrelated to A's message, or contradicts what was said earlier\n"
    "3 = loosely related\n"
    "5 = clearly and sensibly answers A's last message\n"
    "Answer with one digit."
)


class Judge:
    def __init__(self, model: str = JUDGE):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map={"": 0}).eval()
        self.digits = [self.tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 6)]

    def __call__(self, pairs: list[tuple[str, str]], batch: int = 24) -> list[float]:
        """pairs: (chat prompt ending in 'B:', reply) -> expected score 1..5."""
        torch, out = self.torch, []
        w = torch.arange(1, 6, dtype=torch.float32)
        for k in range(0, len(pairs), batch):
            texts = [
                self.tok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": ASK.format(chat=p.removesuffix("B:").rstrip(), reply=r)}],
                    tokenize=False, add_generation_prompt=True)
                for p, r in pairs[k:k + batch]
            ]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1, self.digits].float()
            out += (torch.softmax(logits, -1).cpu() @ w).tolist()
        return out


def main() -> None:
    import rerank
    from select_winners import CAPS

    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top", type=int, default=4)
    a = ap.parse_args()
    banned = [CAPS[k][0] for k in ("game", "job")]
    rows = [json.loads(l) for l in a.raw.read_text(encoding="utf-8").splitlines() if l.strip()]
    todo = []
    for ri, r in enumerate(rows):
        ok = [ci for ci, c in enumerate(r["cands"])
              if not c[3] and len(c[0].split()) >= 2 and not any(rx.search(c[0].lower()) for rx in banned)]
        ok.sort(key=lambda ci: -r["cands"][ci][1])
        todo += [(ri, ci) for ci in ok[:a.top]]
    j = Judge()
    scores = j([(rerank.prompt_text(rows[ri]), rows[ri]["cands"][ci][0]) for ri, ci in todo])
    got = dict(zip(todo, scores))
    for ri, r in enumerate(rows):
        r["cands"] = [list(c[:4]) + [got.get((ri, ci))] for ci, c in enumerate(r["cands"])]
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"judged {len(todo):,} candidates over {len(rows):,} prompts, mean coherence {sum(scores) / max(1, len(scores)):.2f}")


if __name__ == "__main__":
    main()
