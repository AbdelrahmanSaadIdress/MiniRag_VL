import logging
from dataclasses import asdict
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from chunking.utils import pick_ancestor_id
from controllers.RAGController import RAGStatus
from controllers import RAGController, RouterController, HistoryController, ChatController
from controllers.ChatController import ChatStatus, NO_CONTEXT_MESSAGE
from models.enums import ResponseSignal, RouteEnum
from helpers import get_settings, Settings
from models.enums import ResponseSignal
from graph import GraphExtractor, index_chunks_into_graph

from utils.metrices import RAG_ANSWERS

logger = logging.getLogger("uvicorn.error")

rag_router = APIRouter(
    prefix="/api/v1/rag",
    tags=["rag"],
)


def _build_controller(request: Request, chunk_model=None) -> RAGController:
    return RAGController(
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
        graph_client=getattr(request.app, "graph_client", None),
        chunk_model=chunk_model,
    )
async def _build_chat_controller(request: Request, project_model) -> ChatController:
    app = request.app
    session_model = await app.SessionModel.create_instance(db_client=app.db_client)
    question_model = await app.QuestionModel.create_instance(db_client=app.db_client)
    chunk_model = await app.DataChunkModel.create_instance(db_client=app.db_client)

    return ChatController(
        rag_controller=_build_controller(request, chunk_model),
        router=RouterController(app.generation_client, app.template_parser),
        history=HistoryController(session_model, question_model,
                                app.generation_client, app.template_parser),
        project_model=project_model,
        session_model=session_model,
        question_model=question_model,
        embedding_client=app.embedding_client,
        chat_question_cls=app.ChatQuestion,
    )

async def _load_parent_texts(chunk_model, project_id, leaves, levels_up: int) -> dict:
    """Hierarchical chunking: fetch the parent chunk text of each leaf."""
    if levels_up <= 0:
        return {}
    wanted = {
        pid for pid in (pick_ancestor_id(c.chunk_metadata, levels_up) for c in leaves) if pid
    }
    if not wanted:
        return {}
    parents = await chunk_model.get_chunks_by_node_ids(
        project_id=project_id, node_ids=list(wanted)
    )
    return {p.chunk_metadata["node_id"]: p.chunk_text for p in parents}


# ───────────────────────────── index / push ─────────────────────────────

class PushRequest(BaseModel):
    file_id: Optional[str] = None      # asset name returned by /data; omit = whole project
    do_reset: Optional[int] = 0


@rag_router.post("/index/push/{project_id}")
async def index_project(request: Request, project_id: str, push_request: PushRequest,
                        app_settings: Settings = Depends(get_settings)):
    project_model = await request.app.ProjectModel.create_instance(
        db_client=request.app.db_client
    )
    chunk_model = await request.app.DataChunkModel.create_instance(
        db_client=request.app.db_client
    )
    project = await project_model.get_project_or_create_one(project_id=project_id)

    if not project:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.PROJECT_NOT_FOUND_ERROR.value},
        )

    # ── resolve the file (same behaviour as /process) ──
    asset_record = None
    if push_request.file_id:
        asset_model = await request.app.AssetModel.create_instance(
            db_client=request.app.db_client
        )
        asset_record = await asset_model.get_asset_record_by_id_and_name(
            asset_project_id=project.project_id,
            asset_name=push_request.file_id,
        )
        if asset_record is None:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"signal": ResponseSignal.FILE_ID_ERROR.value},
            )

    rag_controller = _build_controller(request)
    levels_up = app_settings.RETRIEVAL_PARENT_LEVELS_UP

    # ── reset ──
    if push_request.do_reset:
        if asset_record:
            await rag_controller.delete_asset_vectors(project=project, asset_id=asset_record.id, chunk_model=chunk_model)
        else:
            await rag_controller.reset_vector_db_collection(project=project)

    # ── page through the right chunks ──
    def fetch(page_no):
        if asset_record:
            return chunk_model.get_asset_chunks(asset_id=asset_record.id, page_no=page_no)
        return chunk_model.get_project_chunks(project_id=project.project_id, page_no=page_no)

    extractor = GraphExtractor(
        generate_fn=lambda p: request.app.chunking_generation_client.generate_text(
            message=p, chat_history=[], max_output_tokens=800, temperature=0.0),
        template_parser=request.app.template_parser,
        max_chars=app_settings.GRAPH_EXTRACTION_MAX_CHARS,
    )

    page_no, inserted = 1, 0
    while True:
        page_chunks, _ = await fetch(page_no)
        if not page_chunks:
            break
        page_no += 1

        leaves = [c for c in page_chunks if (c.chunk_metadata or {}).get("is_leaf", True)]
        if not leaves:
            continue
        chunk_ids = [c.id for c in leaves]

        parent_texts = await _load_parent_texts(chunk_model, project.project_id, leaves, levels_up)
        is_inserted = await rag_controller.index_into_vector_db(
            project=project, chunks=leaves, chunks_ids=chunk_ids,
            do_reset=False, parent_texts=parent_texts, parent_levels_up=levels_up,
        )
        if not is_inserted:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"signal": ResponseSignal.INSERT_INTO_VECTORDB_ERROR.value},
            )
        inserted += len(leaves)
        if app_settings.GRAPH_ENABLED and request.app.graph_client is not None:
            await index_chunks_into_graph(
                request.app.graph_client, extractor, project.project_id,
                leaves, app_settings.GRAPH_EXTRACTION_MAX_WORKERS,
            )

    await project_model.bump_index_version(project.project_id)
    return JSONResponse(content={
        "signal": ResponseSignal.INSERT_INTO_VECTORDB_SUCCESS.value,
        "inserted_items_count": inserted,
        "file_id": push_request.file_id,
    })

# ───────────────────────────── index info ─────────────────────────────

@rag_router.get("/index/info/{project_id}")
async def get_project_index_info(request: Request, project_id: str):
    project_model = await request.app.ProjectModel.create_instance(
        db_client=request.app.db_client
    )
    project = await project_model.get_project_or_create_one(project_id=project_id)

    collection_info = await _build_controller(request).get_vector_db_collection_info(
        project=project
    )
    if collection_info is None:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"signal": ResponseSignal.VECTORDB_SEARCH_ERROR.value,
                    "detail": "No index exists for this project yet"},
        )

    return JSONResponse(content={
        "signal": ResponseSignal.VECTORDB_COLLECTION_RETRIEVED.value,
        "collection_info": collection_info,
    })


# ───────────────────────────── search ─────────────────────────────

class SearchRequest(BaseModel):
    text: str
    limit: Optional[int] = 5
    score_threshold: Optional[float] = None     # overrides RETRIEVAL_SCORE_THRESHOLD


@rag_router.post("/index/search/{project_id}")
async def search_index(request: Request, project_id: str, search_request: SearchRequest):
    project_model = await request.app.ProjectModel.create_instance(
        db_client=request.app.db_client
    )
    project = await project_model.get_project_or_create_one(project_id=project_id)

    results = await _build_controller(request).search_vector_db_collection(
        project=project,
        text=search_request.text,
        limit=search_request.limit,
        score_threshold=search_request.score_threshold,
    )

    if results is None:        # the search itself failed (embedding / vector DB error)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.VECTORDB_SEARCH_ERROR.value},
        )

    return JSONResponse(content={
        "signal": ResponseSignal.VECTORDB_SEARCH_SUCCESS.value,
        "results": [asdict(r) for r in results],      # [] when nothing matched
    })


# ───────────────────────────── answer ─────────────────────────────

class AnswerRequest(SearchRequest):
    session_id: Optional[str] = None    # omit to start a new conversation
    language: Optional[str] = None      # "ar" | "en" | omit = automatic
    debug: Optional[bool] = False       # include full_prompt and chat_history

@rag_router.post("/index/answer/{project_id}")
async def answer_rag(request: Request, project_id: str, answer_request: AnswerRequest,
                    background_tasks: BackgroundTasks):
    app = request.app
    if getattr(app, "SessionModel", None) is None:
        return JSONResponse(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            content={"signal": ResponseSignal.RAG_ANSWER_ERROR.value,
                    "detail": "Chat history requires DB_PROVIDER=POSTGRESQL"},
        )

    project_model = await app.ProjectModel.create_instance(db_client=app.db_client)
    project = await project_model.get_project(project_id=project_id)
    if project is None:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"signal": ResponseSignal.PROJECT_NOT_FOUND_ERROR.value},
        )

    chat = await _build_chat_controller(request, project_model)
    result = await chat.answer(
        project=project,
        question=answer_request.text,
        session_uuid=answer_request.session_id,
        limit=answer_request.limit or 5,
        score_threshold=answer_request.score_threshold,
    )

    if result.status == ChatStatus.SESSION_NOT_FOUND:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND,
                            content={"signal": ResponseSignal.SESSION_NOT_FOUND_ERROR.value})
    if result.status == ChatStatus.SESSION_PROJECT_MISMATCH:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST,
                            content={"signal": ResponseSignal.SESSION_PROJECT_MISMATCH.value})

    RAG_ANSWERS.labels(
        answer_source=result.answer_source or "failed",
        route=result.route.value if result.route else "none",
    ).inc()

    # fold old turns into the summary AFTER the response is sent
    if result.needs_summary and result.session_pk is not None:
        background_tasks.add_task(chat.history.summarize_if_needed, result.session_pk)

    content = {
        "session_id": result.session_uuid,
        "route": result.route.value if result.route else None,
        "answer_source": result.answer_source,
    }

    if result.status == ChatStatus.BLOCKED:
        signal = (ResponseSignal.RAG_OTHER_PROJECT
                if result.route == RouteEnum.OTHER_PROJECT
                else ResponseSignal.RAG_OUT_OF_SCOPE)
        return JSONResponse(content={
            **content, "signal": signal.value, "answer": None,
            "message": result.message, "suggested_project_id": result.suggested_project_id,
            "sources": [],
        })

    if result.status == ChatStatus.NO_CONTEXT:
        return JSONResponse(content={
            **content, "signal": ResponseSignal.RAG_NO_CONTEXT.value,
            "answer": None, "message": NO_CONTEXT_MESSAGE, "sources": [],
        })

    if result.status != ChatStatus.OK:
        logger.error("RAG answer failed: %s", result.detail)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={**content, "signal": ResponseSignal.RAG_ANSWER_ERROR.value,
                    "detail": result.detail},
        )

    content.update({
        "signal": ResponseSignal.RAG_ANSWER_SUCCESS.value,
        "answer": result.answer,
        "sources": result.sources,
    })
    if answer_request.debug and result.rag_result:
        content["full_prompt"] = result.rag_result.full_prompt
        content["chat_history"] = result.rag_result.chat_history

    return JSONResponse(content=content)