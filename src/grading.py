"""Automatic grading of one answer against one test case. Pure functions, no LLM,
so the scores are exactly reproducible (the faithfulness judge lives in eval.py)."""
import re

ABSTAIN_RE = re.compile(
    r"\bi (?:don't|do not|can't|cannot) (?:know|find|answer)|\bi'm not sure|\bi am not sure"
    r"|not (?:in|part of|covered (?:in|by)|included in|found in|present in|available in) the (?:srd|system reference)"
    r"|(?:isn't|is not|aren't|are not) (?:in|part of|covered (?:in|by)|included in) the (?:srd|system reference)"
    r"|no (?:information|mention|details?|rules?) (?:about|on|for|regarding) .{0,60}(?:in|from) the (?:srd|passages|provided)"
    r"|the (?:provided )?passages do not (?:mention|cover|contain|include)",
    re.I)
CLARIFY_RE = re.compile(r"clarification\s*:", re.I)
CITE_RE = re.compile(r"\[(\d+)\]")


def norm(text):
    text = text.replace("’", "'").replace("‘", "'").replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def abstained(answer):
    # Only the opening counts: a correct answer that adds "the SRD says nothing about X"
    # at the end is not an abstention.
    head = norm(answer)[:220]
    return bool(ABSTAIN_RE.search(head))


def clarified(answer):
    a = answer.strip()
    if CLARIFY_RE.search(a):
        return True
    last = [l for l in a.splitlines() if l.strip()]
    return bool(last) and last[-1].strip().endswith("?") and len(a) < 600


def facts_ok(answer, facts):
    """facts: list of groups; each group is a list of regex alternatives. All groups must match."""
    a = norm(answer)
    return all(any(re.search(alt, a, re.I) for alt in group) for group in facts)


def evidence_found(passages, evidence):
    """Which evidence strings appear in at least one of the passages."""
    texts = [norm(p["section"] + " " + p["text"]) for p in passages]
    return [ev for ev in evidence if any(norm(ev) in t for t in texts)]


def changes_ok(executed, expected):
    """expected: list of dicts (subset of keys checked); executed must match exactly in count."""
    if len(executed) != len(expected):
        return False
    for e, x in zip(executed, expected):
        if any(e.get(k) != v for k, v in x.items()):
            return False
    return True


def grade(case, out):
    ans = out["answer"] or ""
    passages = out.get("passages", [])
    ab, cl = abstained(ans), clarified(ans)
    t = case["type"]

    if t == "noanswer":
        correct = ab
    elif t == "ambiguous":
        correct = cl and not ab
    else:
        correct = (not ab) and facts_ok(ans, case["facts"])

    expected_changes = case.get("changes", [])
    if t == "multi" and "changes" in case:
        task = correct and changes_ok(out.get("changes", []), expected_changes)
    else:
        # no sheet change was asked for: any executed change is a failure
        task = correct and not out.get("changes")

    evidence = case.get("evidence", [])
    recall = None
    cite_support = None
    cite_valid = None
    if evidence and t in ("doc", "multi"):
        recall = len(evidence_found(passages, evidence)) / len(evidence) if passages else 0.0
        if passages and not ab:
            nums = {int(n) for n in CITE_RE.findall(ans)}
            by_n = {p["n"]: p for p in passages}
            cite_valid = bool(nums) and all(n in by_n for n in nums)
            cited = [by_n[n] for n in nums if n in by_n]
            cite_support = bool(evidence_found(cited, evidence))

    return {
        "correct": int(correct),
        "abstained": int(ab),
        "clarified": int(cl),
        "task_success": int(task),
        "recall_at_k": recall,
        "cite_support": None if cite_support is None else int(cite_support),
        "cite_valid": None if cite_valid is None else int(cite_valid),
    }
