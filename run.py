"""Runs one level on the whole test set, once per trial seed, and saves every raw
answer to runs/<run>.jsonl. Grading happens afterwards in eval.py, so the numbers
can always be recomputed from these files.

python run.py --level 0            # the three trials of level 0
python run.py --level 2 --cases M01 M04
python run.py --all                # levels 0 to 3
"""
import argparse
import datetime as dt
import json
import time
import zlib

from src import config
from src.check_testset import load_testset
from src.levels import LEVELS, VARIANTS


def case_seed(trial_seed, case_id):
    # stable across runs and machines (unlike hash()), different for every case
    return trial_seed * 100000 + zlib.crc32(case_id.encode()) % 100000


def run_level(level, cases, seeds, tag=""):
    fn = LEVELS[level]
    config.RUNS.mkdir(exist_ok=True)
    for trial_seed in seeds:
        name = f"L{level}{('_' + tag) if tag else ''}_seed{trial_seed}"
        path = config.RUNS / f"{name}.jsonl"
        done = set()
        if path.exists():
            with open(path, encoding="utf-8") as f:
                done = {json.loads(l)["case_id"] for l in f if l.strip()}
        t0 = time.perf_counter()
        with open(path, "a", encoding="utf-8") as f:
            for case in cases:
                if case["id"] in done:
                    continue
                confirm_log = []

                def confirm(desc, _case=case, _log=confirm_log):
                    ok = bool(_case.get("confirm", True))  # simulated user answer
                    _log.append({"action": desc, "confirmed": ok})
                    return ok

                out = fn(case["question"], case_seed(trial_seed, case["id"]), confirm=confirm,
                         **VARIANTS.get(tag, {}))
                out["confirmations"] = confirm_log
                row = {"run": name, "level": level, "tag": tag, "trial_seed": trial_seed,
                       "date": dt.datetime.now().isoformat(timespec="seconds"),
                       "model": config.LLM_MODEL, "case_id": case["id"], "out": out}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{name} {case['id']} {out['latency_s']:.1f}s  {out['answer'][:90]!r}")
        print(f"== {name}: {time.perf_counter() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, choices=[0, 1, 2, 3])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int, default=config.TRIAL_SEEDS)
    ap.add_argument("--tag", default="", help="name of a variant run (kept apart from the main runs)")
    args = ap.parse_args()
    cases = load_testset()
    if args.cases:
        cases = [c for c in cases if c["id"] in args.cases]
    levels = [0, 1, 2, 3] if args.all else [args.level]
    for lvl in levels:
        run_level(lvl, cases, args.seeds, args.tag)


if __name__ == "__main__":
    main()
