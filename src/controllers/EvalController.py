import asyncio
import logging
import math
import re
import time
from typing import List, Optional

import numpy as np
from langchain_core.embeddings import Embeddings

from .BaseController import BaseController
from .RAGController import RAGStatus
from .RouterController import _extract_json
from stores.llm.LLMEnums import DocumentTypeEnum

logger = logging.getLogger("uvicorn")

HIT_THRESHOLD = 0.8            # share of the evidence found in a retrieved context
EVIDENCE_IN_PASSAGE = 0.9      # a generated evidence quote must really be in its passage

QUESTION_TYPES = [
    "factual - asks for a specific fact, number, name or definition",
    "explanatory - asks how or why something works or happens",
]

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"\w+", re.UNICODE)


class EvalError(Exception):
    """A problem the caller can fix (shown as HTTP 400)."""

# ───────────────────────── text matching ─────────────────────────

def _norm(text: Optional[str]) -> str:
    return _WS.sub(" ", (text or "").lower()).strip()

def coverage(evidence: str, context: str) -> float:
    """How much of `evidence` appears in `context`: 1.0 for an exact (whitespace-
    and case-insensitive) match, otherwise the share of evidence word-pairs
    found in the context. Language independent, works for Arabic."""
    ev, ctx = _norm(evidence), _norm(context)
    if not ev or not ctx:
        return 0.0
    if ev in ctx:
        return 1.0
    ev_tokens = _TOKEN.findall(ev)
    ctx_tokens = _TOKEN.findall(ctx)
    if len(ev_tokens) < 2:
        return float(bool(ev_tokens) and ev_tokens[0] in set(ctx_tokens))
    ev_pairs = set(zip(ev_tokens, ev_tokens[1:]))
    ctx_pairs = set(zip(ctx_tokens, ctx_tokens[1:]))
    return len(ev_pairs & ctx_pairs) / len(ev_pairs)

def _stats(values) -> dict:
    arr = np.array([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return {"mean": None, "p50": None, "p95": None}
    return {"mean": float(arr.mean()), "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95))}


def _mean(values) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def _label(metric_name: str) -> str:
    """ragas metric name -> short, stable label."""
    if metric_name.startswith("factual_correctness"):
        return "answer_correctness"
    return {"llm_context_precision_with_reference": "context_precision"}.get(
        metric_name, metric_name)

class _ClientEmbeddings(Embeddings):
    """Lets ragas use the project's own embedding client."""

    def __init__(self, client):
        self.client = client

    def _one(self, text: str) -> list:
        vec = self.client.embed_text(text=text, document_type=DocumentTypeEnum.QUERY.value)
        if not vec:
            raise RuntimeError("Embedding failed")
        return list(vec)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._one(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._one(text)


def _cohere_is_finished(response) -> bool:
    ok = {"stop", "STOP", "COMPLETE", "end_turn"}
    for generations in response.generations:
        for g in generations:
            reason = (g.generation_info or {}).get("finish_reason")
            if reason is None and getattr(g, "message", None) is not None:
                meta = g.message.response_metadata or {}
                reason = meta.get("finish_reason") or meta.get("stop_reason")
            if reason is not None and reason not in ok:
                return False
    return True

class EvalController(BaseController):
    """Per-file evaluation: test set -> pipeline -> retrieval metrics -> ragas -> save."""

    def __init__(self, rag_controller, llm_client, embedding_client, chunk_model,
                run_model, template_parser, eval_run_cls):
        super().__init__()
        self.rag = rag_controller
        self.llm = llm_client
        self.embedding_client = embedding_client
        self.chunk_model = chunk_model
        self.run_model = run_model
        self.template_parser = template_parser
        self.eval_run_cls = eval_run_cls

    # ───────────────────────── main flow ─────────────────────────

    async def run(self, project, asset, num_questions: int, top_k: int,
                testset_run_id: Optional[str] = None):
        s = self.app_settings
        started = time.perf_counter()

        chunks = await self._load_leaf_chunks(asset.id)
        if not chunks:
            raise EvalError("This file has no chunks yet. Process it (and index it) first.")
        strategy = (chunks[0].chunk_metadata or {}).get("chunking_strategy") or "UNSTRUCTURED"

        # 1. test set
        if testset_run_id:
            samples = await self._reuse_testset(testset_run_id, project, asset, num_questions)
            testset_source = f"reused from run {testset_run_id}"
        else:
            samples = await self._generate_testset(chunks, num_questions)
            testset_source = "generated"
        
        if len(samples) < 3:
            raise EvalError("Could not obtain enough valid test questions from this file "
                            "(too little text, or the eval LLM returned unusable output).")

        # 2. run the real pipeline (no router, cache or history), one question at a time
        rows = await self._answer_all(project, samples, top_k)

        # 3. deterministic retrieval metrics
        self._retrieval_metrics(rows)

        # 4. ragas (LLM-judged); a failure here must not lose the rest
        ragas_means, ragas_error = await self._score_with_ragas(rows)

        # 5. aggregate + save
        answered = [r for r in rows if r["status"] == RAGStatus.OK.value]
        summary = {
            "questions": len(rows),
            "top_k": top_k,
            "answered": len(answered),
            "answered_rate": len(answered) / len(rows),
            "hit_rate": _mean([1.0 if r["hit"] else 0.0 for r in rows]),
            "mrr": _mean([1.0 / r["rank"] if r["rank"] else 0.0 for r in rows]),
            "ragas": ragas_means,
            "ragas_error": ragas_error,
            "latency_ms": {
                "retrieval": _stats([r["retrieval_ms"] for r in rows]),
                "generation": _stats([r["generation_ms"] for r in answered]),
                "total": _stats([r["total_ms"] for r in rows]),
            },
            "eval_duration_s": round(time.perf_counter() - started, 1),
        }
        config = {
            "top_k": top_k, "questions_requested": num_questions, "testset": testset_source,
            "n_chunks_in_file": len(chunks),
            "eval_llm": s.EVAL_LLM_MODEL_ID, "rag_generation_model": s.GENERATION_MODEL_ID,
            "embedding_model": s.EMBEDDING_MODEL_ID, "vector_db": s.VECTOR_DB_BACKEND,
            "score_threshold": s.RETRIEVAL_SCORE_THRESHOLD,
            "parent_levels_up": s.RETRIEVAL_PARENT_LEVELS_UP,
            "context_max_chars": s.RETRIEVAL_CONTEXT_MAX_CHARS,
            "chunking_strategy": strategy,
        }
        record = self.eval_run_cls(
            eval_project_id=project.project_id, eval_asset_id=asset.id,
            eval_asset_name=asset.asset_name, chunking_strategy=strategy,
            config=config, summary=summary, samples=rows,
        )
        return await self.run_model.create_run(record)

    # ───────────────────────── chunks ─────────────────────────

    async def _load_leaf_chunks(self, asset_id) -> list:
        chunks, page = [], 1
        while True:
            rows, total_pages = await self.chunk_model.get_asset_chunks(
                asset_id=asset_id, page_no=page, page_size=200)
            if not rows:
                break
            chunks.extend(rows)
            if page >= total_pages:
                break
            page += 1
        leaves = [c for c in chunks if (c.chunk_metadata or {}).get("is_leaf", True)]
        return sorted(leaves, key=lambda c: c.chunk_order)

    def _sample_passages(self, chunks: list, n: int) -> list:
        """Evenly spaced over the document; oversampled because some are skipped."""
        min_chars = self.app_settings.EVAL_MIN_CHUNK_CHARS
        usable = [c for c in chunks if len((c.chunk_text or "").strip()) >= min_chars] or list(chunks)
        want = min(len(usable), int(n * 1.5) + 1)
        positions = np.linspace(0, len(usable) - 1, num=want).round().astype(int)
        picked, seen = [], set()
        for p in positions:
            if int(p) not in seen:
                seen.add(int(p))
                picked.append(usable[int(p)])
        return picked

    async def _generate_testset(self, chunks: list, n: int) -> list:
        passages = self._sample_passages(chunks, n)
        results = []
        for i, c in enumerate(passages):
            result = await self._generate_one(
                c,
                QUESTION_TYPES[i % len(QUESTION_TYPES)],
            )
            results.append(result)

        samples, seen = [], set()
        for r in results:
            if r is None or _norm(r["question"]) in seen:
                continue
            seen.add(_norm(r["question"]))
            samples.append(r)
        return samples[:n]

    async def _generate_one(self, chunk, question_type: str) -> Optional[dict]:
        passage = (chunk.chunk_text or "").strip()[:3500]
        prompt = self.template_parser.get("evaluation", "testset_prompt",
                                        {"question_type": question_type, "passage": passage}, language='en')
        try:
            raw = await asyncio.to_thread(
                self.llm.generate_text, message=prompt, chat_history=[],
                max_output_tokens=600, temperature=0.2)
        except Exception:
            logger.exception("Test-set generation call failed")
            return None
        data = _extract_json(raw)
        if not data or data.get("skip"):
            return None
        question, answer, evidence = (str(data.get(k) or "").strip()
                                    for k in ("question", "answer", "evidence"))
        if len(question) < 10 or not answer or not evidence:
            return None
        if coverage(evidence, passage) < EVIDENCE_IN_PASSAGE:
            return None          # the quote is not really in the passage: hallucinated
        return {"question": question, "reference": answer, "evidence": evidence,
                "question_type": question_type.split(" - ")[0]}

    async def _reuse_testset(self, run_id: str, project, asset, n: int) -> list:
        previous = await self.run_model.get_run_by_uuid(run_id)
        if previous is None:
            raise EvalError("testset_run_id not found")
        if previous.eval_project_id != project.project_id or previous.eval_asset_id != asset.id:
            raise EvalError("testset_run_id belongs to a different project or file")
        keep = ("question", "reference", "evidence", "question_type")
        return [{k: s[k] for k in keep} for s in previous.samples][:n]

    # ───────────────────────── pipeline ─────────────────────────

    async def _answer_all(self, project, samples: list, top_k: int) -> list:
        rows = []
        for sample in samples:
            t0 = time.perf_counter()
            res = await self.rag.answer_rag_question(
                project=project, query=sample["question"], limit=top_k)
            total_ms = (time.perf_counter() - t0) * 1000
            rows.append({
                **sample,
                "status": res.status.value,
                "answer": res.answer,
                "contexts": res.contexts,
                "retrieval_ms": round(res.retrieval_ms, 1),
                "generation_ms": round(res.generation_ms, 1),
                "total_ms": round(total_ms, 1),
            })
        return rows

    @staticmethod
    def _retrieval_metrics(rows: list) -> None:
        for r in rows:
            r["rank"] = 0
            for position, ctx in enumerate(r["contexts"], start=1):
                if coverage(r["evidence"], ctx) >= HIT_THRESHOLD:
                    r["rank"] = position
                    break
            r["hit"] = r["rank"] > 0

    # ───────────────────────── ragas ─────────────────────────

    async def _score_with_ragas(self, rows: list):
        scored = [r for r in rows if r["status"] == RAGStatus.OK.value and r["contexts"]]
        if not scored:
            return {}, "no answered questions to score"
        try:
            per_metric = await asyncio.to_thread(self._ragas_sync, scored)
            means = {label: _mean(values) for label, values in per_metric.items()}
            if all(v is None for v in means.values()):
                return {}, "every ragas judge call failed; check the server log for 'Exception raised in Job'"
        except Exception as e:
            logger.exception("ragas evaluation failed")
            return {}, f"{type(e).__name__}: {e}"

        for i, r in enumerate(scored):
            r["scores"] = {label: values[i] for label, values in per_metric.items()}
        return {label: _mean(values) for label, values in per_metric.items()}, None

    def _ragas_sync(self, rows: list) -> dict:
        import pandas as pd
        from langchain_cohere import ChatCohere
        from ragas import evaluate, EvaluationDataset
        from ragas.dataset_schema import SingleTurnSample
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import ( Faithfulness, FactualCorrectness,
                                    LLMContextPrecisionWithReference, LLMContextRecall,
                                    ResponseRelevancy)
        from ragas.run_config import RunConfig
        s = self.app_settings
        judge = LangchainLLMWrapper(
            ChatCohere(model=s.EVAL_LLM_MODEL_ID, cohere_api_key=s.EVAL_LLM_API_KEY,
                    temperature=0, max_tokens=4096, max_retries=2),
            is_finished_parser=_cohere_is_finished,
        )
        embeddings = LangchainEmbeddingsWrapper(_ClientEmbeddings(self.embedding_client))

        dataset = EvaluationDataset(samples=[
            SingleTurnSample(user_input=r["question"], retrieved_contexts=r["contexts"],
                            response=r["answer"], reference=r["reference"])
            for r in rows
        ])
        metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(),
                LLMContextRecall(), FactualCorrectness()]

        result = evaluate(
            dataset=dataset, metrics=metrics, llm=judge, embeddings=embeddings,
            run_config=RunConfig(timeout=180, max_workers=s.EVAL_CONCURRENCY,
                                max_retries=5, max_wait=60),
            raise_exceptions=False, show_progress=False,
        )
        df = result.to_pandas()
        out = {}
        for metric in metrics:
            if metric.name in df.columns:
                out[_label(metric.name)] = [None if pd.isna(v) else float(v)
                                            for v in df[metric.name]]
        if not out:
            raise RuntimeError(f"ragas returned no metric columns (got {list(df.columns)})")
        return out