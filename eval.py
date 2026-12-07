"""Recomputes every number of the report from the raw answers in runs/.

Outputs
  results.csv                one line per run (= one level, one trial seed): all metrics
  report/per_case.csv        one line per (case, level): successes out of 3 trials
  report/results.md          the tables of the report (levels 0-3, case by case, retrieval)
  report/fig_levels.png      main chart

python eval.py               # uses the cached faithfulness judgments (runs/judge_cache.json)
python eval.py --no-judge    # skips faithfulness
"""
import argparse
import collections
import hashlib
import json
import statistics as st

import pandas as pd

from src import config, llm
from src.check_testset import load_testset
from src.grading import grade, abstained, evidence_found

REPORT = config.ROOT / "report"
JUDGE_CACHE = config.RUNS / "judge_cache.json"
LEVEL_NAMES = {"N0": "N0 LLM seul", "N1": "N1 RAG", "N2": "N2 Agent", "N3": "N3 Agent + rerank",
               "N2b": "N2b Agent, description d'outil", "N3b": "N3b N2b + rerank",
               "N2c": "N2c Agent + passages N1", "N3c": "N3c N2c + rerank"}
TAG_SUFFIX = {"": "", "searchfirst": "b", "context": "c"}

JUDGE_PROMPT = """You check whether an answer about D&D rules is supported by source passages.

PASSAGES:
{passages}

ANSWER:
{answer}

Is every statement about the rules in the ANSWER supported by the PASSAGES?
Ignore style, citations and dice results. Reply with exactly one word: YES or NO."""


# --------------------------------------------------------------------- loading
def load_runs(include_tags=tuple(TAG_SUFFIX)):
    rows = []
    for path in sorted(config.RUNS.glob("L*_seed*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("tag", "") in include_tags:
                        rows.append(r)
    return rows


# ------------------------------------------------------------- faithfulness
def judge_faithful(answer, passages, cache):
    text = "\n\n".join(f"[{p['n']}] {p['text']}" for p in passages)
    key = hashlib.sha1((answer + "\x00" + text).encode("utf-8")).hexdigest()
    if key not in cache:
        msg = llm.chat([{"role": "user", "content": JUDGE_PROMPT.format(passages=text, answer=answer)}],
                       seed=0, temperature=0.0)
        cache[key] = msg.get("content", "").strip().upper().startswith("YES")
    return cache[key]


# --------------------------------------------------------------------- grading
def grade_all(rows, cases, use_judge):
    by_id = {c["id"]: c for c in cases}
    cache = json.loads(JUDGE_CACHE.read_text(encoding="utf-8")) if JUDGE_CACHE.exists() else {}
    graded = []
    for r in rows:
        case = by_id.get(r["case_id"])
        if case is None:
            continue
        out = r["out"]
        g = grade(case, out)
        g["faithful"] = None
        if use_judge and r["level"] >= 1 and case["type"] == "doc" and out["passages"] and not g["abstained"]:
            g["faithful"] = int(judge_faithful(out["answer"], out["passages"], cache))
        graded.append({
            "run": r["run"], "key": f"N{r['level']}{TAG_SUFFIX[r.get('tag', '')]}",
            "level": r["level"], "tag": r.get("tag", ""), "trial_seed": r["trial_seed"],
            "date": r["date"], "model": r["model"], "case_id": case["id"], "type": case["type"],
            "llm_calls": out["llm_calls"], "tokens": out["prompt_tokens"] + out["completion_tokens"],
            "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
            "latency_s": out["latency_s"], "n_tools": len(out.get("trace", [])),
            "searched": int(any(t["tool"] == "search_rules" for t in out.get("trace", []))) if r["level"] >= 2 else None,
            **g,
        })
    if use_judge:
        JUDGE_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return pd.DataFrame(graded)


def mean(s):
    s = s.dropna()
    return float(s.mean()) if len(s) else float("nan")


def run_metrics(df):
    """One line per run: the metrics of the protocol."""
    out = []
    for run, d in df.groupby("run", sort=False):
        typ = lambda t: d[d["type"] == t]
        out.append({
            "run": run, "key": d["key"].iloc[0], "level": int(d["level"].iloc[0]), "tag": d["tag"].iloc[0],
            "trial_seed": int(d["trial_seed"].iloc[0]), "date": d["date"].min(), "model": d["model"].iloc[0],
            "n_cases": len(d),
            "accuracy_all": mean(d["correct"]),
            "accuracy_doc": mean(typ("doc")["correct"]),
            "accuracy_multi": mean(typ("multi")["correct"]),
            "abstention_noanswer": mean(typ("noanswer")["correct"]),
            "false_abstention_doc_multi": mean(d[d["type"].isin(["doc", "multi"])]["abstained"]),
            "clarification_ambiguous": mean(typ("ambiguous")["correct"]),
            "recall_at_5": mean(d["recall_at_k"]),
            "citations_correct": mean(d["cite_support"]),
            "faithfulness": mean(d["faithful"]),
            "task_success_all": mean(d["task_success"]),
            "task_success_multi": mean(typ("multi")["task_success"]),
            "tokens_per_request": mean(d["tokens"]),
            "latency_s_per_request": mean(d["latency_s"]),
            "llm_calls_per_request": mean(d["llm_calls"]),
        })
    return pd.DataFrame(out)


def pass_k(df, key, types=None):
    """pass^k: share of cases that succeed in every one of the k trials."""
    d = df[df["key"] == key]
    if types:
        d = d[d["type"].isin(types)]
    per_case = d.groupby("case_id")["task_success"].agg(["sum", "count"])
    return float((per_case["sum"] == per_case["count"]).mean())


# ------------------------------------------------------------ retrieval only
def retrieval_ablation(cases):
    from src.retrieval import get_retriever
    R = get_retriever()
    rows = []
    variants = [("BM25 seul", "bm25", False), ("Dense seul (bge-small)", "dense", False),
                ("Hybride RRF (niveaux 1-2)", "hybrid", False), ("Hybride RRF + rerank (niveau 3)", "hybrid", True)]
    ev_cases = [c for c in cases if c.get("evidence")]
    for name, mode, rerank in variants:
        for k in (1, 5):
            rec = []
            for c in ev_cases:
                ps = R.search(c["question"], k=k, mode=mode, rerank=rerank)
                rec.append(len(evidence_found(ps, c["evidence"])) / len(c["evidence"]))
            rows.append({"variant": name, "k": k, "recall": sum(rec) / len(rec), "n_cases": len(ev_cases)})
    return pd.DataFrame(rows).pivot(index="variant", columns="k", values="recall").reindex(
        [v[0] for v in variants])


# --------------------------------------------------------------------- report
def fmt(x, pct=True):
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    return f"{100 * x:.0f} %" if pct else f"{x:.0f}"


def keys_present(runs):
    return [k for k in LEVEL_NAMES if k in set(runs["key"])]


def level_table(df, runs):
    keys = keys_present(runs)
    lines = ["| Mesure | " + " | ".join(LEVEL_NAMES[k] for k in keys) + " |",
             "|---|" + "---|" * len(keys)]
    spec = [
        ("Exactitude (40 cas)", "accuracy_all"),
        ("Exactitude, 20 cas documentés", "accuracy_doc"),
        ("Exactitude, 10 cas multi-étapes", "accuracy_multi"),
        ("Abstention correcte (5 sans réponse)", "abstention_noanswer"),
        ("Fausse abstention (30 cas avec réponse)", "false_abstention_doc_multi"),
        ("Demande de précision (5 ambigus)", "clarification_ambiguous"),
        ("Recall@5 des passages", "recall_at_5"),
        ("Citations correctes", "citations_correct"),
        ("Fidélité (juge LLM, cas documentés)", "faithfulness"),
        ("Réussite de la tâche, 10 multi-étapes", "task_success_multi"),
    ]
    for label, col in spec:
        cells = []
        for k in keys:
            v = runs[runs["key"] == k][col].dropna()
            if len(v) == 0 or k == "N0" and col in ("recall_at_5", "citations_correct", "faithfulness"):
                cells.append("-")
                continue
            sd = float(v.std(ddof=0)) if len(v) > 1 else 0
            cells.append(f"{100 * v.mean():.0f} % (±{100 * sd:.0f})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("| pass^3, 10 multi-étapes | " + " | ".join(f"{100 * pass_k(df, k, ['multi']):.0f} %" for k in keys) + " |")
    lines.append("| pass^3, 40 cas | " + " | ".join(f"{100 * pass_k(df, k):.0f} %" for k in keys) + " |")
    for label, col, f in [("Tokens par demande", "tokens_per_request", "{:.0f}"),
                          ("Appels LLM par demande", "llm_calls_per_request", "{:.1f}"),
                          ("Latence par demande (s)", "latency_s_per_request", "{:.1f}")]:
        cells = [f.format(runs[runs["key"] == k][col].mean()) for k in keys]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


PAIRS = [("N0", "N1"), ("N1", "N2"), ("N2", "N3"), ("N0", "N3"), ("N2", "N2b"), ("N1", "N2c"), ("N2c", "N3c"),
         ("N0", "N3c")]


def case_by_case(df):
    per = df.groupby(["case_id", "type", "key"])["task_success"].sum().unstack("key").fillna(0).astype(int)
    per = per[[k for k in LEVEL_NAMES if k in per.columns]]
    lines = ["| Passage | Cas améliorés | Cas dégradés | Inchangés |", "|---|---|---|---|"]
    details = []
    for a, b in PAIRS:
        if a not in per or b not in per:
            continue
        up = per[per[b] > per[a]].index.get_level_values(0).tolist()
        down = per[per[b] < per[a]].index.get_level_values(0).tolist()
        same = len(per) - len(up) - len(down)
        lines.append(f"| {a} → {b} | {len(up)} | {len(down)} | {same} |")
        details.append(f"- {a} → {b} : améliorés {', '.join(up) or 'aucun'} ; dégradés {', '.join(down) or 'aucun'}")
    return per, "\n".join(lines) + "\n\n" + "\n".join(details)


COLORS = {"N0": "#9aa5b1", "N1": "#3e7cb1", "N2": "#e07a2f", "N3": "#f2b880", "N2b": "#c9a227", "N3b": "#e6d48a",
          "N2c": "#5a9e6f", "N3c": "#a8d5b5"}


def figure(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [("accuracy_doc", "Exactitude\n(documentés)"), ("accuracy_multi", "Exactitude\n(multi-étapes)"),
               ("abstention_noanswer", "Abstention\ncorrecte"), ("clarification_ambiguous", "Demande de\nprécision"),
               ("task_success_multi", "Réussite tâche\n(multi-étapes)")]
    keys = keys_present(runs)
    fig, ax = plt.subplots(figsize=(8, 3.0), dpi=200)
    w = 0.8 / len(keys)
    for j, k in enumerate(keys):
        r = runs[runs["key"] == k]
        vals = [100 * r[m].mean() for m, _ in metrics]
        errs = [100 * (float(r[m].std(ddof=0)) if len(r) > 1 else 0) for m, _ in metrics]
        xs = [i + (j - (len(keys) - 1) / 2) * w for i in range(len(metrics))]
        ax.bar(xs, vals, w, yerr=errs, capsize=1.5, label=LEVEL_NAMES[k], color=COLORS[k],
               error_kw={"elinewidth": 0.6})
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m[1] for m in metrics], fontsize=8)
    ax.set_ylabel("% (moyenne sur 3 essais)", fontsize=8)
    ax.set_ylim(0, 105)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2), frameon=False)
    fig.tight_layout()
    fig.savefig(REPORT / "fig_levels.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--no-retrieval", action="store_true")
    args = ap.parse_args()

    REPORT.mkdir(exist_ok=True)
    cases = load_testset()
    df = grade_all(load_runs(), cases, use_judge=not args.no_judge)
    runs = run_metrics(df)
    runs.round(4).to_csv(config.RESULTS_CSV, index=False)
    df.to_csv(REPORT / "per_trial.csv", index=False)

    per, cbc = case_by_case(df)
    per.to_csv(REPORT / "per_case.csv")

    parts = ["## Résultats par niveau (moyenne sur 3 essais, ± écart-type)\n", level_table(df, runs),
             "\n\n## Comparaison cas par cas (réussite de la tâche, sur 3 essais)\n", cbc]
    if not args.no_retrieval:
        ab = retrieval_ablation(cases)
        parts += ["\n\n## Recherche seule : Recall@k sur les cas avec passages attendus\n",
                  "| Variante | Recall@1 | Recall@5 |", "|---|---|---|"]
        parts += [f"| {v} | {100 * r[1]:.0f} % | {100 * r[5]:.0f} % |" for v, r in ab.iterrows()]
    ag = df[df["level"] >= 2]
    if len(ag):
        parts += ["\n\n## Comportement de l'agent\n",
                  "| Niveau | A cherché dans le SRD (cas documentés) | A cherché (tous cas) | Outils par demande |",
                  "|---|---|---|---|"]
        for k in [k for k in ("N2", "N3", "N2b", "N3b", "N2c", "N3c") if k in set(ag["key"])]:
            d = ag[ag["key"] == k]
            dd = d[d["type"] == "doc"]
            parts.append(f"| {k} | {100 * dd['searched'].mean():.0f} % | {100 * d['searched'].mean():.0f} % | "
                         f"{d['n_tools'].mean():.1f} |")
    (REPORT / "results.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    figure(runs)
    print("\n".join(parts))
    print(f"\nwritten: {config.RESULTS_CSV.name}, report/results.md, report/per_case.csv, report/fig_levels.png")


if __name__ == "__main__":
    main()
