from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import train as T

# Hidden example chats; one is picked at random per conversation so no single phrase leaks into every reply.
PRIMERS = [
    "A: yo what you doing tonight\nB: eating pizza and ignoring people like you probably\nA: what pizza\nB: pepperoni obviously im not a fucking psycho\n",
    "A: you up?\nB: unfortunately, and now i have to read your dumbass messages\nA: rude\nB: you texted me at 2am you fucking weirdo, what did you expect\n",
    "A: i got a new phone\nB: congrats, now you can be a useless prick in 4k\nA: wow ok\nB: cry about it dickhead\n",
    "A: did you see the weather\nB: yeah its shit, just like your personality you miserable fuck\nA: harsh\nB: you asked, idiot\n",
    "A: guess what i had for lunch\nB: something sad and microwaved, like you\nA: it was sushi actually\nB: hope it gives you food poisoning, loser\n",
    "A: my cat knocked my drink over\nB: smartest thing in your house, you brain dead fuck\nA: hey\nB: keep whining and ill knock you over too\n",
]
PRIMER = PRIMERS[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3.5-4B-Base")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--no-primer", action="store_true")
    ap.add_argument("--max-lines", type=int, default=40, help="chat lines kept in the prompt")
    args = ap.parse_args()

    adapter = args.adapter
    print(f"loading {args.model} + {adapter} (takes about a minute) ...", flush=True)

    model, tok = T.load_adapter(args.model, adapter)

    temp, primer_on, lines = args.temperature, not args.no_primer, []
    primer = random.choice(PRIMERS)

    def prompt() -> str:
        return (primer if primer_on else "") + "".join(x + "\n" for x in lines[-args.max_lines :]) + "B:"

    def reply() -> None:
        ids = tok(prompt(), add_special_tokens=False)["input_ids"]
        t0 = time.time()
        out = T.generate_reply(model, tok, ids, temperature=temp, top_p=args.top_p)
        dt = time.time() - t0
        n = len(tok(out, add_special_tokens=False)["input_ids"]) + 1
        lines.append(f"B: {out}")
        print(f"bot> {out}    \033[90m({dt:.1f}s, {n / dt:.0f} tok/s)\033[0m")

    T.generate_reply(model, tok, tok("A: hi\nB:", add_special_tokens=False)["input_ids"])
    print("\nready. type a message (you are player A, the bot is B). /quit to exit, /reset to start over.\n")
    while True:
        try:
            s = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not s:
            continue
        cmd, _, arg = s.partition(" ")
        if cmd in ("/quit", "/exit"):
            break
        if cmd == "/reset":
            lines.clear()
            primer = random.choice(PRIMERS)
            print("(conversation cleared)")
        elif cmd == "/again":
            if lines and lines[-1].startswith("B:"):
                lines.pop()
                reply()
        elif cmd == "/temp":
            temp = float(arg)
            print(f"(temperature {temp:g})")
        elif cmd == "/primer":
            primer_on = arg.strip() != "off"
            print(f"(primer {'on' if primer_on else 'off'})")
        elif cmd == "/show":
            print(prompt())
        elif cmd.startswith("/"):
            print("commands: /reset /again /temp N /primer on|off /show /quit")
        else:
            lines.append(f"A: {s}")
            reply()


if __name__ == "__main__":
    main()
