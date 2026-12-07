"""Interactive demo, for the video: ask the same question to one level or to all four.

python demo.py "What does the grappled condition do?"          # all four levels
python demo.py --level 2 "Sable takes 30 damage. Update her sheet."
python demo.py --level 3                                         # interactive chat
python demo.py --variant none --level 2 "..."                    # N2 as first designed

Levels 2 and 3 use the "context" variant by default (N2c / N3c, the final system):
the agent starts with the level 1 passages. --variant none gives N2 / N3.
"""
import argparse
import sys

from src import config
from src.levels import LEVELS, VARIANTS

NAMES = {0: "Niveau 0 - LLM seul", 1: "Niveau 1 - RAG", 2: "Niveau 2 - Agent",
         3: "Niveau 3 - Agent + reranking"}
SUFFIX = {"none": "", "context": " (N{l}c : passages du niveau 1 + outils)",
          "searchfirst": " (N{l}b : description d'outil)"}


def ask_user(description):
    reply = input(f"\n  >> Action irréversible : {description}\n  >> Confirmer ? [o/N] ").strip().lower()
    return reply in ("o", "oui", "y", "yes")


def show_step(name, args, out):
    print(f"  [outil] {name}({', '.join(f'{k}={v!r}' for k, v in args.items())})")
    first = out.splitlines()[0] if out else ""
    print(f"          -> {first[:150]}{'...' if len(out) > 150 else ''}")


def answer(level, question, seed, variant="context"):
    kw = VARIANTS.get(variant, {}) if level >= 2 else {}
    suffix = SUFFIX[variant].format(l=level) if level >= 2 else ""
    print(f"\n=== {NAMES[level]}{suffix} ===")
    out = LEVELS[level](question, seed, confirm=ask_user, on_step=show_step, **kw)
    print(out["answer"])
    if out["passages"] and level >= 1:
        print("\n  Passages : " + "; ".join(f"[{p['n']}] {p['section']}" for p in out["passages"])[:600])
    print(f"  ({out['llm_calls']} appel(s) LLM, {out['prompt_tokens'] + out['completion_tokens']} tokens, "
          f"{out['latency_s']:.1f} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--level", type=int, choices=[0, 1, 2, 3])
    ap.add_argument("--seed", type=int, default=config.TRIAL_SEEDS[0])
    ap.add_argument("--variant", default="context", choices=["none", "context", "searchfirst"])
    args = ap.parse_args()
    levels = [args.level] if args.level is not None else [0, 1, 2, 3]
    if args.question:
        for l in levels:
            answer(l, args.question, args.seed, args.variant)
        return
    print("Question (ligne vide pour quitter)")
    for line in sys.stdin:
        q = line.strip()
        if not q:
            break
        for l in levels:
            answer(l, q, args.seed, args.variant)
        print("\nQuestion :")


if __name__ == "__main__":
    main()
