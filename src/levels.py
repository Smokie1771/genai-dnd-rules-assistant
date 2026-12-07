"""The four levels. Same model, same sampling, same system prompt everywhere.

level 0: LLM alone
level 1: + retrieved passages (hybrid BM25 + dense, fused by RRF)  -> one change: retrieval
level 2: + tools in an agent loop (search is one of the tools)     -> one change: tools/agent
level 3: + cross-encoder reranking inside the search tool          -> one change: reranking
"""
import json

from . import config, llm
from .retrieval import get_retriever
import copy

from .tools import GameState, IRREVERSIBLE, SCHEMAS, SEARCH_FIRST_DESCRIPTION

SYSTEM_PROMPT = """You are a rules assistant for a Dungeons & Dragons 5th edition game master.
The reference is the System Reference Document 5.1 (SRD), the free subset of the D&D 5e rules.
Player characters at the table: Brakka (fighter 5), Ilyra (wizard 3), Sable (rogue 4), Maren (cleric 2).

Rules for your answers:
- If numbered SRD passages are given to you, base your answer on them and cite them like [1] or [2][3].
- If the answer is not in the SRD, or you are not sure, start your answer with "I don't know" and say briefly why. Never invent rules.
- If the request is ambiguous (missing character, spell, weapon or target), do not guess: ask one short question that starts with "Clarification:".
- If tools are available, use them for dice rolls, character sheets and attacks instead of inventing numbers.
- Be concise: a few sentences, numbers included."""


def format_passages(passages, start=1):
    lines = []
    for i, p in enumerate(passages, start=start):
        lines.append(f"[{i}] ({p['section']}, p.{p['page']}) {p['text']}")
    return "\n\n".join(lines)


def _result(answer, usage, passages=None, citations_map=None, trace=None, state=None):
    return {
        "answer": answer,
        "passages": [{"n": n, "id": p["id"], "section": p["section"], "text": p["text"]}
                     for n, p in (citations_map or {}).items()] if citations_map else
                    [{"n": i, "id": p["id"], "section": p["section"], "text": p["text"]}
                     for i, p in enumerate(passages or [], start=1)],
        "trace": trace or [],
        "changes": state.changes if state else [],
        **usage.as_dict(),
    }


# ---------------------------------------------------------------- level 0
def level0(question, seed, **_):
    usage = llm.Usage()
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    msg = llm.chat(msgs, seed, usage)
    return _result(msg.get("content", ""), usage)


# ---------------------------------------------------------------- level 1
def level1(question, seed, **_):
    usage = llm.Usage()
    passages = get_retriever().search(question, k=config.TOP_K)
    user = f"SRD passages:\n\n{format_passages(passages)}\n\nQuestion: {question}"
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    msg = llm.chat(msgs, seed, usage)
    return _result(msg.get("content", ""), usage, passages=passages)


# ------------------------------------------------------------ levels 2, 3
def _always_yes(_description):
    return True


def agent(question, seed, rerank=False, confirm=_always_yes, on_step=None, search_first=False,
          initial_search=False, **_):
    """Hand-written agent loop: the model asks for tools, we run them and feed the
    results back, until it answers in plain text or MAX_STEPS is reached.

    confirm(description) -> bool is called before any irreversible action.
    """
    usage = llm.Usage()
    state = GameState(seed)
    retriever = get_retriever()
    cited = {}          # passage number -> passage, numbered across all searches
    trace = []
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    schemas = SCHEMAS
    if search_first:
        schemas = copy.deepcopy(SCHEMAS)
        schemas[0]["function"]["description"] = SEARCH_FIRST_DESCRIPTION

    if initial_search:
        # variant "context" (N2c / N3c): the agent starts with the level 1 passages, as in N1,
        # and can still call every tool (including search_rules) afterwards
        found = retriever.search(question, k=config.TOP_K, rerank=rerank)
        for i, p in enumerate(found, start=1):
            cited[i] = p
        msgs[1]["content"] = f"SRD passages:\n\n{format_passages(found)}\n\nQuestion: {question}"

    def run_tool(name, args):
        if name == "search_rules":
            found = retriever.search(args.get("query", question), k=config.TOP_K, rerank=rerank)
            start = len(cited) + 1
            for i, p in enumerate(found, start=start):
                cited[i] = p
            return format_passages(found, start=start)
        if name in IRREVERSIBLE:
            desc = f"{name}({json.dumps(args)})"
            if not confirm(desc):
                return json.dumps({"status": "cancelled", "reason": "the user refused this action"})
        fn = getattr(state, name, None)
        if fn is None:
            return json.dumps({"error": f"unknown tool {name}"})
        return json.dumps(fn(**args))

    answer = ""
    for step in range(config.MAX_STEPS + 1):
        # last round: no tools offered, so the model has to answer
        tools = schemas if step < config.MAX_STEPS else None
        msg = llm.chat(msgs, seed + step, usage, tools=tools)
        calls = msg.get("tool_calls") or []
        msgs.append({"role": "assistant", "content": msg.get("content", ""), "tool_calls": calls})
        if not calls:
            answer = msg.get("content", "")
            break
        for call in calls:
            fn = call.get("function", {})
            name, args = fn.get("name", ""), fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            try:
                out = run_tool(name, args)
            except Exception as e:  # tool errors go back to the model, as a real tool would
                out = json.dumps({"error": str(e)})
            trace.append({"tool": name, "args": args, "result": out[:2000]})
            if on_step:
                on_step(name, args, out)
            msgs.append({"role": "tool", "content": out, "tool_name": name})
    return _result(answer, usage, citations_map=cited, trace=trace, state=state)


def level2(question, seed, **kw):
    return agent(question, seed, rerank=False, **kw)


def level3(question, seed, **kw):
    return agent(question, seed, rerank=True, **kw)


LEVELS = {0: level0, 1: level1, 2: level2, 3: level3}

# variants of a level, selected with run.py --tag (one change each)
VARIANTS = {"searchfirst": {"search_first": True}, "context": {"initial_search": True}}
