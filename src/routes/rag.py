from fastapi import FastAPI, APIRouter, status, Request
from fastapi.responses import JSONResponse
from controllers import RAGController
from models.enums import ResponseSignal

from pydantic import BaseModel
from typing import Optional
import logging

import asyncio
from fastapi import Depends
from helpers import get_settings, Settings
from chunking.utils import pick_ancestor_id

logger = logging.getLogger('uvicorn.error')

rag_router = APIRouter(
    prefix="/api/v1/rag",
    tags=["rag"],
)


class PushRequest(BaseModel):
    do_reset: Optional[int] = 0

async def _load_parent_texts(chunk_model, project_oid, leaves, levels_up: int) -> dict:
    if levels_up <= 0:
        return {}
    wanted = {
        pid for pid in (pick_ancestor_id(c.chunk_metadata, levels_up) for c in leaves) if pid
    }
    if not wanted:
        return {}
    parents = await chunk_model.get_chunks_by_node_ids(
        project_id=project_oid, node_ids=list(wanted)
    )
    return {p.chunk_metadata["node_id"]: p.chunk_text for p in parents}


@rag_router.post("/index/push/{project_id}")
async def index_project(request: Request, project_id: str, push_request: PushRequest,
                        app_settings: Settings = Depends(get_settings)):
    project_model = await request.app.ProjectModel.create_instance(db_client=request.app.db_client)
    chunk_model = await request.app.DataChunkModel.create_instance(db_client=request.app.db_client)
    project = await project_model.get_project_or_create_one(project_id=project_id)

    if not project:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.PROJECT_NOT_FOUND_ERROR.value},
        )

    rag_controller = RAGController(
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
    )
    levels_up = app_settings.RETRIEVAL_PARENT_LEVELS_UP

    if push_request.do_reset:                       # reset ONCE, before the loop
        rag_controller.reset_vector_db_collection(project=project)

    page_no, idx, inserted = 1, 0, 0
    while True:
        page_chunks, _ = await chunk_model.get_project_chunks(
            project_id=project.id, page_no=page_no
        )
        if not page_chunks:
            break
        page_no += 1

        # embed leaves only; chunks from non-hierarchical strategies count as leaves
        leaves = [c for c in page_chunks if (c.chunk_metadata or {}).get("is_leaf", True)]
        if not leaves:
            continue

        parent_texts = await _load_parent_texts(chunk_model, project.id, leaves, levels_up)
        chunks_ids = list(range(idx, idx + len(leaves)))
        idx += len(leaves)

        is_inserted = await asyncio.to_thread(     # embedding calls are blocking
            rag_controller.index_into_vector_db,
            project=project, chunks=leaves, chunks_ids=chunks_ids, do_reset=False,
            parent_texts=parent_texts, parent_levels_up=levels_up,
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

@rag_router.get("/index/info/{project_id}")
async def get_project_index_info(request: Request, project_id: int):
    project_model = await request.app.ProjectModel.create_instance(
        db_client=request.app.db_client
    )
    project = await project_model.get_project_or_create_one(
            project_id=project_id
        )
    rag_controller = RAGController(
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
    )
    collection_info = rag_controller.get_vector_db_collection_info(project=project)

    return JSONResponse(
        content={
            "signal": ResponseSignal.VECTORDB_COLLECTION_RETRIEVED.value,
            "collection_info": collection_info
        }
    )


class SearchRequest(BaseModel):
    text: str
    limit: Optional[int] = 5

@rag_router.post("/index/search/{project_id}")
async def search_index(request: Request, project_id: int, search_request: SearchRequest):
    project_model = await request.app.ProjectModel.create_instance(
        db_client=request.app.db_client
    )

    project = await project_model.get_project_or_create_one(
        project_id=project_id
    )

    rag_controller = RAGController(
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
    )

    results = rag_controller.search_vector_db_collection(
        project=project, text=search_request.text, limit=search_request.limit
    )

    if not results:
        return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "signal": ResponseSignal.VECTORDB_SEARCH_ERROR.value
                }
            )
    
    return JSONResponse(
        content={
            "signal": ResponseSignal.VECTORDB_SEARCH_SUCCESS.value,
            "results": [result.dict() for result in results.points]
        }
    )

@rag_router.post("/index/answer/{project_id}")
async def answer_rag(request: Request, project_id: int, search_request: SearchRequest):
    project_model = await request.app.ProjectModel.create_instance(
        db_client=request.app.db_client
    )

    project = await project_model.get_project_or_create_one(
        project_id=project_id
    )

    rag_controller = RAGController(
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
    )

    answer, full_prompt, chat_history = rag_controller.answer_rag_question(
        project=project,
        query=search_request.text,
        limit=search_request.limit,
    )

    if not answer:
        return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "signal": ResponseSignal.RAG_ANSWER_ERROR.value
                }
        )
    
    return JSONResponse(
        content={
            "signal": ResponseSignal.RAG_ANSWER_SUCCESS.value,
            "answer": answer,
            "full_prompt": full_prompt,
            "chat_history": chat_history
        }
    )