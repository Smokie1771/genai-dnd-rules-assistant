"""Sanity checks on the test set (no LLM involved):
- 40 cases with the planned split (20 doc / 10 multi / 5 noanswer / 5 ambiguous)
- every evidence quote exists word for word in at least one SRD passage
- every reference answer passes its own grading rules

Run: python -m src.check_testset
"""
import collections
import json

from . import config
from .grading import evidence_found, facts_ok, abstained, clarified
from .retrieval import load_chunks


def load_testset():
    with open(config.TESTSET, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    cases = load_testset()
    chunks = load_chunks()
    counts = collections.Counter(c["type"] for c in cases)
    print("cases:", len(cases), dict(counts))
    assert counts == {"doc": 20, "multi": 10, "noanswer": 5, "ambiguous": 5}, counts
    problems = 0
    for c in cases:
        for ev in c.get("evidence", []):
            hits = [p["id"] for p in chunks if evidence_found([p], [ev])]
            if not hits:
                print(f"{c['id']}: evidence not found: {ev!r}")
                problems += 1
        if c["type"] in ("doc", "multi") and not facts_ok(c["expected"], c["facts"]):
            print(f"{c['id']}: reference answer fails its own facts")
            problems += 1
        if c["type"] == "noanswer" and not abstained(c["expected"]):
            print(f"{c['id']}: reference answer is not detected as an abstention")
            problems += 1
        if c["type"] == "ambiguous" and not clarified(c["expected"]):
            print(f"{c['id']}: reference answer is not detected as a clarification")
            problems += 1
    print("OK" if problems == 0 else f"{problems} problem(s)")


if __name__ == "__main__":
    main()
