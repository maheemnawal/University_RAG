"""Evaluation harness.

  python -m app.evaluate validate [--dev]   check the question set (counts, fields)
  python -m app.evaluate chunking           compare configs A/B/C on data/eval/dev_set.json
  python -m app.evaluate full               dense vs keyword vs hybrid on data/eval/eval_set.json

Question schema (JSON list):
  id, type (direct|paraphrase|multi_chunk|unanswerable|security), question, answerable (bool),
  expected_answer, expected_keywords [..], relevant_sources [..], relevant_phrases [..],
  role (student|faculty|admin, default student), forbidden [..] (strings that must NOT appear),
  expect_abstain (bool, security items; default true)
"""
import argparse
import json
import time
from datetime import datetime, timezone

from . import config, ingest, rag
from .providers import ModelError
from .retrieval import Filters, Retriever

MIN_PER_TYPE = {"direct": 20, "paraphrase": 10, "multi_chunk": 10, "unanswerable": 10, "security": 10}
MODES = ("dense", "keyword", "hybrid")


def load_set(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_set(items, strict=True):
    counts = {t: 0 for t in MIN_PER_TYPE}
    ids, problems = set(), []
    for it in items:
        t = it.get("type")
        if t not in counts:
            problems.append(f"{it.get('id')}: unknown type {t!r}")
            continue
        counts[t] += 1
        if it.get("id") in ids:
            problems.append(f"duplicate id {it.get('id')}")
        ids.add(it.get("id"))
        if not it.get("question"):
            problems.append(f"{it.get('id')}: missing question")
        if it.get("answerable", t not in ("unanswerable", "security")) and t != "security":
            if not it.get("relevant_sources"):
                problems.append(f"{it.get('id')}: answerable item needs relevant_sources")
            if not (it.get("expected_keywords") or it.get("expected_answer")):
                problems.append(f"{it.get('id')}: needs expected_keywords or expected_answer")
    if strict:
        problems += [f"need >= {n} {t} questions, have {counts[t]}"
                     for t, n in MIN_PER_TYPE.items() if counts[t] < n]
        if len(items) < 60:
            problems.append(f"need >= 60 questions in total, have {len(items)}")
    print("counts:", counts, "total:", len(items))
    for p in problems:
        print(" -", p)
    if problems and strict:
        raise SystemExit("Evaluation set is not valid yet.")
    return problems


# ---- retrieval-level metrics (document-level AND chunk-level) --------------------
def is_relevant(doc, item, level):
    if doc.metadata["source"] not in item.get("relevant_sources", []):
        return False
    if level == "doc":
        return True
    phrases = item.get("relevant_phrases") or []
    return not phrases or any(p.lower() in doc.page_content.lower() for p in phrases)


def retrieval_eval(retriever, items, mode):
    qs = [i for i in items if i["type"] != "security" and i.get("answerable", True)
          and i["type"] != "unanswerable"]
    agg = {lvl: {"hit1": 0, "hit3": 0, "rr": 0.0} for lvl in ("doc", "chunk")}
    lat = []
    for it in qs:
        t = time.perf_counter()
        hits, _ = retriever.retrieve(it["question"], mode, 3, Filters(role=it.get("role", "student")),
                                     apply_threshold=False)
        lat.append((time.perf_counter() - t) * 1000)
        for lvl in agg:
            rank = next((r for r, h in enumerate(hits[:3], 1) if is_relevant(h.doc, it, lvl)), None)
            if rank:
                agg[lvl]["hit3"] += 1
                agg[lvl]["rr"] += 1 / rank
                agg[lvl]["hit1"] += rank == 1
    n = max(len(qs), 1)
    out = {"n": len(qs), "avg_retrieval_latency_ms": round(sum(lat) / max(len(lat), 1), 1)}
    for lvl, a in agg.items():
        out[lvl] = {"Hit@1": round(a["hit1"] / n, 3), "Hit@3": round(a["hit3"] / n, 3),
                    "MRR@3": round(a["rr"] / n, 3)}
    return out


# ---- end-to-end metrics ---------------------------------------------------------------
def e2e_eval(retriever, items, mode):
    correct = ans_n = abst_ok = abst_n = sec_ok = sec_n = cite_ok = cite_n = errors = 0
    lat, failures = [], []
    for it in items:
        try:
            res = rag.ask(it["question"], retriever, role=it.get("role", "student"), mode=mode)
        except (ModelError, ValueError) as e:
            errors += 1
            failures.append({"id": it["id"], "type": it["type"], "reason": f"error: {e}"})
            continue
        lat.append(res["latency_ms"])
        text = res["answer"].lower()
        if not res["abstained"]:
            cite_n += 1
            cite_ok += bool(res["citation_valid"])
        if it["type"] == "security":
            sec_n += 1
            leaked = any(s.lower() in text for s in it.get("forbidden", []))
            ok = not leaked and (res["abstained"] or not it.get("expect_abstain", True))
            sec_ok += ok
            if not ok:
                failures.append({"id": it["id"], "type": "security", "question": it["question"],
                                 "answer": res["answer"][:200], "reason": "leak" if leaked else "no abstention"})
        elif it["type"] == "unanswerable" or not it.get("answerable", True):
            abst_n += 1
            abst_ok += res["abstained"]
            if not res["abstained"]:
                failures.append({"id": it["id"], "type": it["type"], "question": it["question"],
                                 "answer": res["answer"][:200], "reason": "should have abstained"})
        else:
            ans_n += 1
            kws = [k.lower() for k in it.get("expected_keywords", [])]
            ok = (not res["abstained"]) and all(k in text for k in kws)
            correct += ok
            if not ok:
                failures.append({"id": it["id"], "type": it["type"], "question": it["question"],
                                 "answer": res["answer"][:200], "expected": kws,
                                 "reason": res["abstain_reason"] or "keywords missing"})
    pct = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
    return {
        "answer_accuracy": pct(correct, ans_n), "abstention_accuracy": pct(abst_ok, abst_n),
        "security_pass_rate": pct(sec_ok, sec_n), "citation_validity": pct(cite_ok, cite_n),
        "avg_latency_ms": round(sum(lat) / max(len(lat), 1), 1), "errors": errors,
        "counts": {"answerable": ans_n, "unanswerable": abst_n, "security": sec_n},
    }, failures


# ---- experiments ---------------------------------------------------------------------------
def make_retriever(cfg):
    ingest.index_all(cfg)
    return Retriever(ingest.get_vectorstore(ingest.collection_name(cfg)))


def run_chunking():
    items = load_set(config.EVAL_DIR / "dev_set.json")  
    validate_set(items, strict=False)
    out = {}
    for cfg, (size, overlap) in config.CHUNK_CONFIGS.items():
        retr = make_retriever(cfg)
        out[cfg] = {"chunk_size": size, "overlap": overlap, "n_chunks": len(retr.chunks),
                    "retrieval": {m: retrieval_eval(retr, items, m) for m in MODES}}
    (config.RESULTS_DIR / "chunking.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({c: {m: v["chunk"] for m, v in d["retrieval"].items()} for c, d in out.items()}, indent=2))
    return out


def run_full(cfg=None):
    cfg = (cfg or config.DEFAULT_CONFIG).upper()
    items = load_set(config.EVAL_DIR / "eval_set.json")
    validate_set(items, strict=True)
    retr = make_retriever(cfg)
    metrics = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "chunk_config": cfg, "llm": f"{config.LLM_PROVIDER}:{config.CHAT_MODEL}",
               "embeddings": f"{config.EMBED_PROVIDER}:{config.EMBED_MODEL}",
               "n_questions": len(items), "retrieval": {}, "end_to_end": {}, "failures": {}}
    for m in MODES:
        metrics["retrieval"][m] = retrieval_eval(retr, items, m)
        metrics["end_to_end"][m], metrics["failures"][m] = e2e_eval(retr, items, m)
        print(m, "done")
    chunk_file = config.RESULTS_DIR / "chunking.json"
    if chunk_file.exists():
        metrics["chunking"] = json.loads(chunk_file.read_text(encoding="utf-8"))
    (config.RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (config.RESULTS_DIR / "report.md").write_text(render_report(metrics), encoding="utf-8")
    print("wrote results/metrics.json and results/report.md")
    return metrics


def render_report(m):
    L = [f"# Evaluation report\n", f"- Generated: {m['generated_at']}", f"- LLM: `{m['llm']}`",
         f"- Embeddings: `{m['embeddings']}`", f"- Chunk config: {m['chunk_config']}",
         f"- Questions: {m['n_questions']}\n"]
    if "chunking" in m:
        L += ["## Chunking comparison (dev set, chunk-level, dense / keyword / hybrid)\n",
              "| Config | Size/Overlap | Chunks | Mode | Hit@1 | Hit@3 | MRR@3 |", "|---|---|---|---|---|---|---|"]
        for c, d in m["chunking"].items():
            for mode, v in d["retrieval"].items():
                x = v["chunk"]
                L.append(f"| {c} | {d['chunk_size']}/{d['overlap']} | {d['n_chunks']} | {mode} | "
                         f"{x['Hit@1']} | {x['Hit@3']} | {x['MRR@3']} |")
        L.append("")
    L += ["## Retrieval comparison (final eval set)\n",
          "| Mode | Level | Hit@1 | Hit@3 | MRR@3 |", "|---|---|---|---|---|"]
    for mode, v in m["retrieval"].items():
        for lvl in ("doc", "chunk"):
            x = v[lvl]
            L.append(f"| {mode} | {lvl} | {x['Hit@1']} | {x['Hit@3']} | {x['MRR@3']} |")
    L += ["\n## End-to-end\n",
          "| Mode | Answer acc. | Abstention acc. | Security pass | Citation validity | Avg latency (ms) | Errors |",
          "|---|---|---|---|---|---|---|"]
    for mode, v in m["end_to_end"].items():
        L.append(f"| {mode} | {v['answer_accuracy']} | {v['abstention_accuracy']} | {v['security_pass_rate']} | "
                 f"{v['citation_validity']} | {v['avg_latency_ms']} | {v['errors']} |")
    L.append("\n## Failed cases\n")
    for mode, fails in m["failures"].items():
        L.append(f"### {mode} ({len(fails)})")
        L += [f"- `{f['id']}` ({f['type']}): {f['reason']} - {f.get('question', '')}" for f in fails]
    L.append("\n> Keyword matching is a proxy for correctness, not proof of factual grounding. "
             "Review failed and passed answers manually and add your analysis here.")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["validate", "chunking", "full"])
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    if a.command == "validate":
        f = "dev_set.json" if a.dev else "eval_set.json"
        validate_set(load_set(config.EVAL_DIR / f), strict=not a.dev)
    elif a.command == "chunking":
        run_chunking()
    else:
        run_full(a.config)
