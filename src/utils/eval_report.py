"""Builds the markdown tables shown in the eval responses."""

DESCRIPTIONS = {
    "hit_rate": "the evidence for the question was among the retrieved contexts",
    "mrr": "how high the evidence is ranked (1.0 = always first)",
    "faithfulness": "answer claims supported by the contexts (hallucination check)",
    "answer_relevancy": "the answer addresses the question",
    "context_precision": "relevant contexts are ranked first",
    "context_recall": "contexts contain what the reference answer needs",
    "answer_correctness": "factual overlap with the reference answer",
}
RAGAS_ORDER = ["faithfulness", "answer_relevancy", "context_precision",
            "context_recall", "answer_correctness"]


def _cell(value, limit=80) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.replace("|", "\\|").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _f(value, digits=3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def md_table(headers, rows, limit=80) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(_cell(c, limit) for c in row) + " |")
    return "\n".join(lines)


def summary_table(summary: dict) -> str:
    k = summary.get("top_k")
    rows = [
        ["Questions evaluated", summary.get("questions"), "size of the test set"],
        ["Answered rate", _f(summary.get("answered_rate")), "questions that got an answer (not 'no context')"],
        [f"Hit rate@{k}", _f(summary.get("hit_rate")), DESCRIPTIONS["hit_rate"]],
        ["MRR", _f(summary.get("mrr")), DESCRIPTIONS["mrr"]],
    ]
    ragas = summary.get("ragas") or {}
    for name in RAGAS_ORDER:
        if name in ragas:
            rows.append([name, _f(ragas[name]), DESCRIPTIONS[name]])
    if summary.get("ragas_error"):
        rows.append(["ragas", "failed", summary["ragas_error"]])
    return md_table(["Metric", "Value", "Meaning"], rows, limit=90)


def latency_table(summary: dict) -> str:
    lat = summary.get("latency_ms") or {}
    rows = [[stage, _f(s.get("mean"), 0), _f(s.get("p50"), 0), _f(s.get("p95"), 0)]
            for stage, s in lat.items()]
    return md_table(["Stage", "mean ms", "p50 ms", "p95 ms"], rows)


def questions_table(samples: list) -> str:
    rows = []
    for i, s in enumerate(samples, 1):
        sc = s.get("scores") or {}
        rows.append([i, s["question"], "yes" if s.get("hit") else "no", s.get("rank") or "-",
                    _f(sc.get("faithfulness"), 2), _f(sc.get("answer_correctness"), 2),
                    _f(s.get("total_ms"), 0)])
    return md_table(["#", "Question", "Hit", "Rank", "Faith.", "Correct.", "Total ms"], rows, limit=70)


def comparison_table(runs: list) -> str:
    rows = []
    for r in runs:
        s = r.summary or {}
        ragas = s.get("ragas") or {}
        rows.append([
            r.eval_created_at.strftime("%Y-%m-%d %H:%M"), str(r.run_uuid)[:8], r.chunking_strategy,
            s.get("questions"), s.get("top_k"), _f(s.get("hit_rate"), 2), _f(s.get("mrr"), 2),
            _f(ragas.get("faithfulness"), 2), _f(ragas.get("context_recall"), 2),
            _f(ragas.get("answer_correctness"), 2),
            _f(((s.get("latency_ms") or {}).get("total") or {}).get("p95"), 0),
        ])
    return md_table(["When", "Run", "Chunking", "N", "k", "Hit", "MRR", "Faith.",
                    "Ctx recall", "Correct.", "p95 ms"], rows)


def build_report(run, include_samples: bool = True) -> dict:
    report = {
        "run_id": str(run.run_uuid),
        "project_id": run.eval_project_id,
        "file_id": run.eval_asset_name,
        "chunking_strategy": run.chunking_strategy,
        "created_at": run.eval_created_at.isoformat(),
        "config": run.config,
        "summary": run.summary,
        "summary_table": summary_table(run.summary),
        "latency_table": latency_table(run.summary),
    }
    if include_samples:
        report["questions_table"] = questions_table(run.samples)
        # contexts are stored in the DB but left out of the response (too long)
        report["questions"] = [{k: v for k, v in s.items() if k != "contexts"} for s in run.samples]
    return report


def report_markdown(report: dict) -> str:
    parts = [f"## Evaluation of `{report['file_id']}` ({report['chunking_strategy']}), run {report['run_id']}",
            "### Quality", report["summary_table"],
            "### Latency", report["latency_table"]]
    if "questions_table" in report:
        parts += ["### Per question", report["questions_table"]]
    return "\n\n".join(parts)