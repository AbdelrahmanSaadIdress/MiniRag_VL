import logging
from dataclasses import asdict
from typing import Optional

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from chunking.utils import pick_ancestor_id
from controllers import RAGController
from controllers.RAGController import RAGStatus
from helpers import get_settings, Settings
from models.enums import ResponseSignal

logger = logging.getLogger("uvicorn.error")

rag_router = APIRouter(
    prefix="/api/v1/rag",
    tags=["rag"],
)


def _build_controller(request: Request) -> RAGController:
    return RAGController(
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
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

    rag_controller = _build_controller(request)
    levels_up = app_settings.RETRIEVAL_PARENT_LEVELS_UP

    if push_request.do_reset:                      # reset ONCE, before the loop
        await rag_controller.reset_vector_db_collection(project=project)

    page_no, inserted = 1, 0
    while True:
        page_chunks, _ = await chunk_model.get_project_chunks(
            project_id=project.project_id, page_no=page_no
        )
        if not page_chunks:
            break
        page_no += 1

        # embed leaves only; chunks from non-hierarchical strategies count as leaves
        leaves = [c for c in page_chunks if (c.chunk_metadata or {}).get("is_leaf", True)]
        chunk_ids = [ c.id for c in page_chunks if (c.chunk_metadata or {}).get("is_leaf", True)]
        if not leaves:
            continue

        parent_texts = await _load_parent_texts(chunk_model, project.project_id, leaves, levels_up)
        # vector ids are derived from the chunks, so re-pushing never collides
        is_inserted = await rag_controller.index_into_vector_db(
            project=project,
            chunks=leaves,
            chunks_ids=chunk_ids,
            do_reset=False,
            parent_texts=parent_texts,
            parent_levels_up=levels_up,
        )
        if not is_inserted:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"signal": ResponseSignal.INSERT_INTO_VECTORDB_ERROR.value},
            )
        inserted += len(leaves)

    return JSONResponse(content={
        "signal": ResponseSignal.INSERT_INTO_VECTORDB_SUCCESS.value,
        "inserted_items_count": inserted,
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
    debug: Optional[bool] = False       # include full_prompt and chat_history


@rag_router.post("/index/answer/{project_id}")
async def answer_rag(request: Request, project_id: str, answer_request: AnswerRequest):
    project_model = await request.app.ProjectModel.create_instance(
        db_client=request.app.db_client
    )
    project = await project_model.get_project_or_create_one(project_id=project_id)

    result = await _build_controller(request).answer_rag_question(
        project=project,
        query=answer_request.text,
        limit=answer_request.limit,
        score_threshold=answer_request.score_threshold,
    )

    if result.status == RAGStatus.NO_CONTEXT:
        # nothing relevant was found: say so instead of letting the LLM guess
        return JSONResponse(content={
            "signal": ResponseSignal.RAG_NO_CONTEXT.value,
            "answer": None,
            "message": "I couldn't find relevant information in the documents.",
            "sources": [],
        })

    if result.status != RAGStatus.OK:
        logger.error("RAG answer failed: %s", result.status.value)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "signal": ResponseSignal.RAG_ANSWER_ERROR.value,
                "detail": result.status.value,
            },
        )

    content = {
        "signal": ResponseSignal.RAG_ANSWER_SUCCESS.value,
        "answer": result.answer,
        "sources": result.sources,
    }
    if answer_request.debug:
        content["full_prompt"] = result.full_prompt
        content["chat_history"] = result.chat_history

    return JSONResponse(content=content)