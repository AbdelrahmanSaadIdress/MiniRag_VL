import asyncio
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from .BaseController import BaseController
from .RAGController import RAGStatus, RAGResult
from stores.llm.LLMEnums import DocumentTypeEnum
from models.enums import RouteEnum, AnswerSourceEnum

logger = logging.getLogger("uvicorn")

NO_CONTEXT_MESSAGE = "I couldn't find relevant information in the documents."


class ChatStatus(Enum):
    OK = "ok"
    BLOCKED = "blocked"                  # router said other_project / out_of_scope
    NO_CONTEXT = "no_context"
    SESSION_NOT_FOUND = "session_not_found"
    SESSION_PROJECT_MISMATCH = "session_project_mismatch"
    FAILED = "failed"


@dataclass
class ChatResult:
    status: ChatStatus
    session_uuid: Optional[str] = None
    session_pk: Optional[int] = None
    route: Optional[RouteEnum] = None
    answer: Optional[str] = None
    message: Optional[str] = None
    sources: List[dict] = field(default_factory=list)
    answer_source: Optional[str] = None
    suggested_project_id: Optional[str] = None
    needs_summary: bool = False
    rag_result: Optional[RAGResult] = None
    detail: Optional[str] = None


class ChatController(BaseController):
    """session -> history -> router -> cache -> retrieve + generate -> save."""

    def __init__(self, rag_controller, router, history, project_model,
                session_model, question_model, embedding_client, chat_question_cls):
        super().__init__()
        self.rag = rag_controller
        self.router = router
        self.history = history
        self.project_model = project_model
        self.session_model = session_model
        self.question_model = question_model
        self.embedding_client = embedding_client
        self.chat_question_cls = chat_question_cls

    async def answer(self, project, question: str, language: Optional[str] = None, session_uuid: Optional[str] = None,
                    limit: int = 5, score_threshold: Optional[float] = None) -> ChatResult:
        s = self.app_settings

        # 1. session
        if session_uuid:
            session = await self.session_model.get_session_by_uuid(session_uuid)
            if session is None:
                return ChatResult(status=ChatStatus.SESSION_NOT_FOUND)
            if session.session_project_id != project.project_id:
                return ChatResult(status=ChatStatus.SESSION_PROJECT_MISMATCH)
        else:
            session = await self.session_model.create_session(project.project_id)

        lang = self.rag.template_parser.resolve(
            requested=language, text=question,
            project_language=project.project_language,
        )

        base = dict(session_uuid=str(session.session_uuid), session_pk=session.id)

        # 2. history
        ctx = await self.history.load(session)
        needs_summary = len(ctx.turns) + 1 > s.HISTORY_RECENT_TURNS
        
        # 3. rewrite + route
        others = []
        if s.ROUTER_ENABLED:
            others = await self.project_model.get_other_projects(
                exclude_project_id=project.project_id,
                limit=s.ROUTER_MAX_OTHER_PROJECTS,
            )
        decision = await self.router.decide(
            project=project, question=question, summary=ctx.summary,
            recent_turns_text=self.history.format_turns(ctx.turns),
            other_projects=others, language=lang
        )
        if decision.route != RouteEnum.IN_SCOPE:
            await self._save(session, project, question, decision,
                            response=decision.user_message, docs=None,
                            source=AnswerSourceEnum.ROUTER_BLOCKED)
            return ChatResult(
                status=ChatStatus.BLOCKED, route=decision.route,
                message=decision.user_message,
                suggested_project_id=decision.suggested_project_id,
                answer_source=AnswerSourceEnum.ROUTER_BLOCKED.value,
                needs_summary=needs_summary, **base,
            )

        standalone = decision.standalone_question

        # 4. embed the standalone question ONCE (cache lookup + retrieval + cache store)
        vector = None
        try:
            vector = await asyncio.to_thread(
                self.embedding_client.embed_text,
                text=standalone, document_type=DocumentTypeEnum.QUERY.value,
            )
        except Exception:
            logger.exception("Embedding the question failed")

        # 5. semantic cache: any session of this project, same index version
        if s.CACHE_ENABLED and vector:
            hit = None
            try:
                hit = await self.question_model.find_cached_answer(
                    project_id=project.project_id,
                    index_version=project.index_version,
                    vector=vector,
                    min_score=s.CACHE_SIMILARITY_THRESHOLD,
                )

            except Exception:
                logger.exception("Cache lookup failed, treating as a miss")
            if hit:
                await self._save(session, project, question, decision,
                                response=hit["response_text"], docs=hit["retrieved_docs"],
                                source=AnswerSourceEnum.CACHE)
                return ChatResult(
                    status=ChatStatus.OK, route=RouteEnum.IN_SCOPE,
                    answer=hit["response_text"], sources=hit["retrieved_docs"],
                    answer_source=AnswerSourceEnum.CACHE.value,
                    needs_summary=needs_summary, **base,
                )

        # 6. retrieve + generate
        rag = await self.rag.answer_rag_question(
            project=project, query=standalone, limit=limit,
            score_threshold=score_threshold, query_vector=vector,
            summary=ctx.summary, recent_turns=ctx.turns, language=lang
        )

        if rag.status == RAGStatus.OK:
            await self._save(session, project, question, decision,
                            response=rag.answer, docs=rag.sources,
                            source=AnswerSourceEnum.GENERATED,
                            embedding=vector if s.CACHE_ENABLED else None)
            return ChatResult(
                status=ChatStatus.OK, route=RouteEnum.IN_SCOPE, answer=rag.answer,
                sources=rag.sources, answer_source=AnswerSourceEnum.GENERATED.value,
                needs_summary=needs_summary, rag_result=rag, **base,
            )

        if rag.status == RAGStatus.NO_CONTEXT:
            # saved for history, but without an embedding so it is never served from the cache
            await self._save(session, project, question, decision,
                            response=NO_CONTEXT_MESSAGE, docs=None,
                            source=AnswerSourceEnum.NO_CONTEXT)
            return ChatResult(
                status=ChatStatus.NO_CONTEXT, route=RouteEnum.IN_SCOPE,
                message=NO_CONTEXT_MESSAGE,
                answer_source=AnswerSourceEnum.NO_CONTEXT.value,
                needs_summary=needs_summary, **base,
            )

        return ChatResult(status=ChatStatus.FAILED, detail=rag.status.value, rag_result=rag, **base)

    async def _save(self, session, project, question, decision, response, docs, source,
                    embedding=None):
        """Never let a failed save lose an answer that was already produced."""
        try:
            record = self.chat_question_cls(
                question_session_id=session.id,
                question_project_id=project.project_id,
                question_text=question,
                standalone_question=decision.standalone_question,
                response_text=response,
                retrieved_docs=docs,
                route_decision=decision.route.value,
                router_confidence=(None if decision.confidence is None
                                   else int(round(decision.confidence * 100))),
                answer_source=source.value,
                index_version=project.index_version,
            )
            return await self.question_model.create_question(record, embedding=embedding)
        except Exception:
            logger.exception("Saving the chat turn failed")
            return None