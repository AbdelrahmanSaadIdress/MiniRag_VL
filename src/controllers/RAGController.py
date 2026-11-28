import asyncio
import json
import logging
import uuid
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from .BaseController import BaseController
from stores.llm.LLMEnums import DocumentTypeEnum
from stores.vectordb.RetrievedDocument import RetrievedDocument
from chunking.utils import pick_ancestor_id
from retrieval.fusion import reciprocal_rank_fusion
from utils.metrices import RAG_STAGE_LATENCY

logger = logging.getLogger("uvicorn")

MODE_VECTOR = "vector"
MODE_HYBRID = "hybrid"          # vector + graph + RRF fusion


class RAGStatus(Enum):
    OK = "ok"
    SEARCH_FAILED = "search_failed"
    NO_CONTEXT = "no_context"
    GENERATION_FAILED = "generation_failed"


@dataclass
class RAGResult:
    status: RAGStatus
    answer: Optional[str] = None
    sources: List[dict] = field(default_factory=list)
    full_prompt: Optional[str] = None
    chat_history: Optional[list] = None
    contexts: List[str] = field(default_factory=list)   # the texts the LLM actually saw
    retrieval_ms: float = 0.0                           # embedding + vector search + graph + fusion
    generation_ms: float = 0.0                          # LLM call only
    retrieval_mode: str = MODE_VECTOR


def _to_int(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class RAGController(BaseController):
    """Indexing + retrieval + answering.

    Every public method is async: the provider SDKs (embeddings, vector DB,
    generation) are synchronous, so they run in worker threads and never
    block the event loop.

    Retrieval modes:
      vector  semantic search only
      hybrid  semantic search + graph search, merged with Reciprocal Rank Fusion
              (needs graph_client and chunk_model; falls back to vector otherwise)
    """

    def __init__(self, vectordb_client, generation_client,
                 embedding_client, template_parser,
                 graph_client=None, chunk_model=None):
        super().__init__()

        self.vectordb_client = vectordb_client
        self.generation_client = generation_client
        self.embedding_client = embedding_client
        self.template_parser = template_parser
        self.graph_client = graph_client
        self.chunk_model = chunk_model

    # ───────────────────────────── helpers ─────────────────────────────

    def create_collection_name(self, project_id: str) -> str:
        return f"collection_{project_id}".strip()

    def _collection(self, project) -> str:
        return self.create_collection_name(project_id=project.project_id)

    @staticmethod
    def _record_id(project, chunk) -> str:
        """Deterministic vector id: pushing the same chunk twice overwrites
        itself instead of colliding with unrelated points."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{project.project_id}/{chunk.id}"))

    @staticmethod
    def _payload_metadata(chunk, parent_texts: dict, levels_up: int) -> dict:
        """Chunk metadata + the parent's text (hierarchical chunking)."""
        meta = dict(chunk.chunk_metadata or {})
        meta["asset_id"] = chunk.chunk_asset_id
        parent_id = pick_ancestor_id(meta, levels_up)
        if parent_id and parent_texts.get(parent_id):
            meta["parent_text"] = parent_texts[parent_id]
        return meta

    def _embed_many(self, texts: List[str], document_type: str) -> List[list]:
        """Embed in batches. Uses the provider's embed_texts when it has one,
        otherwise falls back to one call per text. Raises if anything fails."""
        batch_size = self.app_settings.EMBEDDING_BATCH_SIZE
        client = self.embedding_client
        vectors: List[list] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            if hasattr(client, "embed_texts"):
                out = client.embed_texts(batch, document_type=document_type)
            else:
                out = [client.embed_text(text=t, document_type=document_type) for t in batch]

            if self.app_settings.EMBEDDING_BATCH_SLEEP_SECONDS > 0:
                time.sleep(self.app_settings.EMBEDDING_BATCH_SLEEP_SECONDS)

            if not out or len(out) != len(batch) or any(not v for v in out):
                raise RuntimeError(f"Embedding failed for batch starting at {i}")
            vectors.extend(out)

        return vectors

    # ───────────────────────────── collection admin ─────────────────────────────

    async def reset_vector_db_collection(self, project):
        if self.graph_client is not None:
            try:
                await self.graph_client.delete_project(project.project_id)
            except Exception:
                logger.exception("Graph cleanup failed for project %s", project.project_id)
        return await self.vectordb_client.delete_collection(
            collection_name=self._collection(project),
        )

    async def get_vector_db_collection_info(self, project) -> Optional[dict]:
        info = await self.vectordb_client.get_collection_info(
            collection_name=self._collection(project),
        )
        if info is None:
            return None
        return json.loads(json.dumps(info, default=lambda x: getattr(x, "__dict__", str(x))))

    # ───────────────────────────── indexing ─────────────────────────────

    async def _index(self, project, chunks, chunks_ids, do_reset,
                    parent_texts, parent_levels_up) -> bool:
        collection_name = self._collection(project)

        texts = [c.chunk_text for c in chunks]
        metadata = [self._payload_metadata(c, parent_texts, parent_levels_up) for c in chunks]
        chunk_ids = ([i if isinstance(i, int) else str(i) for i in chunks_ids]
                     if chunks_ids else [None] * len(chunks))
        record_ids = [self._record_id(project, c) for c in chunks]

        # 1. embed FIRST: if this fails, an existing collection is left untouched
        vectors = await asyncio.to_thread(
            self._embed_many, texts, DocumentTypeEnum.DOCUMENT.value
        )

        # 2. create (or reset) the collection
        await self.vectordb_client.create_collection(
            collection_name=collection_name,
            embedding_size=self.embedding_client.embedding_size,
            do_reset=do_reset,
        )

        # 3. insert, and actually check the result
        return bool(await self.vectordb_client.insert_many(
            collection_name=collection_name,
            texts=texts,
            metadata=metadata,
            vectors=vectors,
            chunk_ids=chunk_ids,
            record_ids=record_ids,
        ))

    async def index_into_vector_db(self, project, chunks: list,
                                chunks_ids: Optional[list] = None,
                                do_reset: bool = False,
                                parent_texts: Optional[dict] = None,
                                parent_levels_up: int = 0) -> bool:
        """Embed `chunks` and store them. Returns False on any failure."""
        if not chunks:
            return True
        try:
            return await self._index(
                project, chunks, chunks_ids, do_reset,
                parent_texts or {}, parent_levels_up,
            )
        except Exception:
            logger.exception("Indexing into the vector DB failed")
            return False

    # ───────────────────────────── retrieval ─────────────────────────────

    async def search_vector_db_collection(self, project, text: str, limit: int = 10,
                                        score_threshold: Optional[float] = None,
                                        query_vector: Optional[list] = None):
        """Return a list of RetrievedDocument ([] when nothing matches),
        or None when the search itself failed. Pass `query_vector` to reuse
        an embedding that was already computed."""
        threshold = score_threshold
        if threshold is None:
            threshold = self.app_settings.RETRIEVAL_SCORE_THRESHOLD or None

        collection_name = self._collection(project)

        try:
            vector = query_vector
            if not vector:
                vector = await asyncio.to_thread(
                    self.embedding_client.embed_text,
                    text=text, document_type=DocumentTypeEnum.QUERY.value,
                )
            if not vector:
                raise RuntimeError("Query embedding failed")
            return await self.vectordb_client.search_by_vector(
                collection_name=collection_name,
                vector=vector,
                limit=limit,
                score_threshold=threshold,
            )
        except Exception:
            logger.exception("Vector search failed")
            return None

    def _resolve_mode(self, mode: Optional[str]) -> str:
        wanted = (mode or "").lower()
        if not wanted:
            wanted = MODE_HYBRID if self.app_settings.GRAPH_ENABLED else MODE_VECTOR
        if wanted == MODE_HYBRID and (self.graph_client is None or self.chunk_model is None):
            return MODE_VECTOR
        return wanted if wanted in (MODE_VECTOR, MODE_HYBRID) else MODE_VECTOR

    async def retrieve(self, project, text: str, limit: int = 10,
                       score_threshold: Optional[float] = None,
                       query_vector: Optional[list] = None,
                       mode: Optional[str] = None):
        """Stage 1 semantic search, stage 2 graph search, stage 3 RRF fusion.
        Returns (docs, mode_used); docs is None when the vector search failed."""
        mode = self._resolve_mode(mode)
        s = self.app_settings

        if mode == MODE_VECTOR:
            docs = await self.search_vector_db_collection(
                project, text, limit=limit,
                score_threshold=score_threshold, query_vector=query_vector,
            )
            return docs, MODE_VECTOR

        # 1. semantic: fetch more candidates than we finally keep
        vector_docs = await self.search_vector_db_collection(
            project, text, limit=limit * 2,
            score_threshold=score_threshold, query_vector=query_vector,
        )
        if vector_docs is None:
            return None, MODE_HYBRID

        vector_by_id = {}
        for doc in vector_docs:
            cid = _to_int(doc.chunk_id)
            if cid is not None and cid not in vector_by_id:
                vector_by_id[cid] = doc
        vector_ranking = list(vector_by_id)

        # 2. graph: entry points = entities in the question + entities of the top vector hits
        graph_ranking: List[int] = []
        try:
            hits = await self.graph_client.search(
                project_id=project.project_id,
                query=text,
                seed_chunk_ids=vector_ranking[: s.GRAPH_SEED_CHUNKS],
                max_hops=s.GRAPH_MAX_HOPS,
                limit=s.GRAPH_CANDIDATES,
            )
            graph_ranking = [int(h["chunk_id"]) for h in hits]
        except Exception:
            logger.exception("Graph search failed, using vector results only")

        # 3. fusion
        fused = reciprocal_rank_fusion(
            {"vector": vector_ranking, "graph": graph_ranking},
            weights={"vector": s.FUSION_VECTOR_WEIGHT, "graph": s.FUSION_GRAPH_WEIGHT},
            k=s.FUSION_RRF_K,
        )[:limit]

        # texts of chunks that only the graph found
        missing = [cid for cid, _, _ in fused if cid not in vector_by_id]
        graph_docs = {}
        if missing:
            try:
                rows = await self.chunk_model.get_chunks_by_ids(project.project_id, missing)
                for row in rows:
                    meta = dict(row.chunk_metadata or {})
                    meta["asset_id"] = row.chunk_asset_id
                    graph_docs[int(row.id)] = RetrievedDocument(
                        text=row.chunk_text, score=0.0, metadata=meta, chunk_id=int(row.id),
                    )
            except Exception:
                logger.exception("Loading graph-only chunks failed")

        docs: List[RetrievedDocument] = []
        for cid, score, origins in fused:
            base = vector_by_id.get(cid) or graph_docs.get(cid)
            if base is None:
                continue
            meta = dict(base.metadata or {})
            meta["retrieved_by"] = origins
            if cid in vector_by_id:
                meta["vector_score"] = round(float(vector_by_id[cid].score), 4)
            docs.append(RetrievedDocument(
                text=base.text, score=score, metadata=meta, chunk_id=cid,
            ))
        return docs, MODE_HYBRID

    # ───────────────────────────── context assembly ─────────────────────────────

    def _build_context(self, docs) -> List[dict]:
        """Pick the text to show the LLM (parent text when present), drop
        duplicates, and stop at the total character budget."""
        budget = self.app_settings.RETRIEVAL_CONTEXT_MAX_CHARS
        seen, items, used = set(), [], 0

        for doc in docs:
            meta = doc.metadata or {}
            text = (meta.get("parent_text") or doc.text or "").strip()
            if not text or text in seen:
                continue

            remaining = budget - used
            if remaining <= 0:
                break
            if len(text) > remaining:
                if items:          # keep whole documents; stop here
                    break
                text = text[:remaining]   # first document alone exceeds the budget

            seen.add(text)
            used += len(text)

            source = {
                "file": meta.get("source"),
                "page_start": meta.get("page_start"),
                "page_end": meta.get("page_end"),
                "heading_path": meta.get("heading_path"),
                "chunking_strategy": meta.get("chunking_strategy"),
                "retrieved_by": meta.get("retrieved_by"),
                "score": round(float(doc.score), 4),
                "chunk_id": doc.chunk_id,
            }
            items.append({
                "text": text,
                "source": {k: v for k, v in source.items() if v not in (None, "", [])},
            })

        return items

    # ───────────────────────────── answering ─────────────────────────────

    async def answer_rag_question(self, project, query: str, limit: int = 10,
                                score_threshold: Optional[float] = None,
                                query_vector: Optional[list] = None,
                                summary: Optional[str] = None,
                                recent_turns: Optional[list] = None,
                                language: Optional[str] = None,
                                retrieval_mode: Optional[str] = None) -> RAGResult:
        # 1. retrieve (`query` is the standalone question)
        t0 = time.perf_counter()
        docs, mode_used = await self.retrieve(
            project=project, text=query, limit=limit,
            score_threshold=score_threshold, query_vector=query_vector,
            mode=retrieval_mode,
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000
        RAG_STAGE_LATENCY.labels(stage="retrieval").observe(retrieval_ms / 1000)

        if docs is None:
            return RAGResult(status=RAGStatus.SEARCH_FAILED, retrieval_mode=mode_used)
        if not docs:
            return RAGResult(status=RAGStatus.NO_CONTEXT, retrieval_mode=mode_used)

        # 2. build the context (budget, dedup, parents)
        items = self._build_context(docs)
        if not items:
            return RAGResult(status=RAGStatus.NO_CONTEXT, retrieval_mode=mode_used)
        contexts = [item["text"] for item in items]

        # 3. build the prompts
        system_prompt = self.template_parser.get("rag", "system_prompt", {}, language=language)
        if summary:
            system_prompt += "\n\n" + self.template_parser.get(
                "chat", "history_summary_block", {"summary": summary},
                language=language
            )
        documents_prompts = "\n".join(
            self.template_parser.get("rag", "document_prompt",
            {
                "doc_num": idx + 1,
                "chunk_text": item["text"],
            },
            language=language
            )
            for idx, item in enumerate(items)
        )
        footer_prompt = self.template_parser.get("rag", "footer_prompt", {"query": query}, language=language)
        full_prompt = "\n\n".join([documents_prompts, footer_prompt])

        client = self.generation_client
        chat_history = [
            client.construct_prompt(message=system_prompt, role=client.enums.SYSTEM.value)
        ]
        for turn in recent_turns or []:
            if turn.response_text:
                chat_history.append(client.construct_prompt(
                    message=turn.question_text, role=client.enums.USER.value))
                chat_history.append(client.construct_prompt(
                    message=turn.response_text, role=client.enums.ASSISTANT.value))

        # 4. generate (pass a copy: providers append to the list they receive)
        t1 = time.perf_counter()
        try:
            answer = await asyncio.to_thread(
                client.generate_text,
                message=full_prompt,
                chat_history=list(chat_history),
            )
        except Exception:
            logger.exception("Answer generation failed")
            answer = None
        generation_ms = (time.perf_counter() - t1) * 1000
        RAG_STAGE_LATENCY.labels(stage="generation").observe(generation_ms / 1000)

        sources = [{"document": i + 1, **item["source"]} for i, item in enumerate(items)]
        common = dict(sources=sources, full_prompt=full_prompt, chat_history=chat_history,
                    contexts=contexts, retrieval_ms=retrieval_ms, generation_ms=generation_ms,
                    retrieval_mode=mode_used)

        if not answer:
            return RAGResult(status=RAGStatus.GENERATION_FAILED, **common)
        return RAGResult(status=RAGStatus.OK, answer=answer, **common)

    async def delete_asset_vectors(self, project, asset_id, chunk_model):
        collection = self._collection(project)
        ids, page = [], 1
        while True:
            rows, total = await chunk_model.get_asset_chunks(asset_id=asset_id, page_no=page, page_size=200)
            if not rows:
                break
            ids.extend(rows)
            if page >= total:
                break
            page += 1
        if self.vectordb_client.__class__.__name__ == "QdrantDBProvider":
            keys = [self._record_id(project, c) for c in ids]
        else:
            keys = [c.id for c in ids]
        deleted = await self.vectordb_client.delete_by_chunk_ids(collection, keys)

        if self.graph_client is not None:
            try:
                await self.graph_client.delete_by_asset(project.project_id, asset_id)
            except Exception:
                logger.exception("Graph cleanup failed for asset %s", asset_id)
        return deleted