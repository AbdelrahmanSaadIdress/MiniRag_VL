import asyncio
import logging
from typing import List, Optional, Literal

from fastapi import APIRouter, Depends, UploadFile, status, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from helpers import get_settings, Settings
from controllers import DataController, ProcessController
from models.enums import ResponseSignal, ProcessingEnum
from models.enums.AssetTypeEnum import AssetTypeEnum
from chunking import ChunkerFactory
from stores.llm.LLMEnums import DocumentTypeEnum
from loading import ImageSummarizer

data_router = APIRouter(
    prefix="/api/v1",
    tags=["data"],
)
logger = logging.getLogger("uvicorn.error")


class DescriptionRequest(BaseModel):
    description: str = Field(..., min_length=10, max_length=2000)
    language: Optional[str] = None      # "en" | "ar"; omit to leave unchanged


def _not_supported(request: Request):
    if getattr(request.app, "SessionModel", None) is None:
        return JSONResponse(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            content={"detail": "Project descriptions require DB_PROVIDER=POSTGRESQL"},
        )
    return None


@data_router.put("/{project_id}/description")
async def set_description(request: Request, project_id: str, body: DescriptionRequest):
    if (resp := _not_supported(request)):
        return resp
    app = request.app
    project_model = await app.ProjectModel.create_instance(db_client=app.db_client)

    if body.language:
        allowed = app.template_parser.available_languages()
        if body.language.strip().lower().split("-")[0] not in allowed:
            return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST,
                                content={"detail": f"language must be one of {allowed}"})

    project = await project_model.set_project_description(project_id, body.description)
    if project is None:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND,
                            content={"signal": ResponseSignal.PROJECT_NOT_FOUND_ERROR.value})
    if body.language:
        project = await project_model.set_project_language(project_id, body.language)

    return {
        "signal": ResponseSignal.PROJECT_DESCRIPTION_UPDATED.value,
        "project_id": project.project_id,
        "description": project.project_description,
        "language": project.project_language,
    }

async def _sample_chunks(chunk_model, project_id: str, k: int = 12) -> list:
    """Chunks spread over the start, middle and end of the project."""
    first, total_pages = await chunk_model.get_project_chunks(
        project_id=project_id, page_no=1, page_size=50)
    pool = list(first)
    for page in sorted({total_pages // 2, total_pages}):
        if page > 1:
            rows, _ = await chunk_model.get_project_chunks(
                project_id=project_id, page_no=page, page_size=50)
            pool.extend(rows)
    step = max(1, len(pool) // k)
    return pool[::step][:k]


@data_router.post("/{project_id}/description/generate")
async def generate_description(request: Request, project_id: str, save: bool = False):
    if (resp := _not_supported(request)):
        return resp
    app = request.app

    project_model = await app.ProjectModel.create_instance(db_client=app.db_client)
    if await project_model.get_project(project_id=project_id) is None:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND,
                            content={"signal": ResponseSignal.PROJECT_NOT_FOUND_ERROR.value})

    chunk_model = await app.DataChunkModel.create_instance(db_client=app.db_client)
    chunks = await _sample_chunks(chunk_model, project_id)
    if not chunks:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST,
                            content={"signal": ResponseSignal.NO_CHUNKS_ERROR.value})

    excerpts = "\n\n".join(f"[{i + 1}] {c.chunk_text[:600]}" for i, c in enumerate(chunks))
    prompt = app.template_parser.get("chat", "project_description_prompt", {"excerpts": excerpts})
    text = await asyncio.to_thread(
        app.generation_client.generate_text,
        message=prompt, chat_history=[], max_output_tokens=300, temperature=0.2,
    )
    if not text or not text.strip():
        return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            content={"detail": "Description generation failed"})

    description = " ".join(text.split())
    if save:
        await project_model.set_project_description(project_id, description)
    return {"project_id": project_id, "description": description, "saved": save}

# ───────────────────────────── Upload ─────────────────────────────

@data_router.post("/data")
async def upload_file(
    request: Request,
    project_id: str,
    file: UploadFile,
    app_settings: Settings = Depends(get_settings),
):
    project_model = await request.app.ProjectModel.create_instance(
        db_client=request.app.db_client
    )
    project = await project_model.get_project_or_create_one(project_id=project_id)

    data_controller = DataController()
    is_valid, response_signal = data_controller.validate_uploaded_file(file)
    if not is_valid:
        logger.error(f"File validation failed: {response_signal.value}")
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": response_signal.value},
        )

    logger.info(
        "File validated successfully | project_id=%s | filename=%s | type=%s | size=%d bytes",
        project_id, file.filename, file.content_type, file.size,
    )

    storage = request.app.storage_client
    file_id = data_controller.generate_unique_file_name(orig_file_name=file.filename)
    storage_key = storage.build_key(project_id, file_id)

    try:
        await storage.upload(
            file=file,
            key=storage_key,
            chunk_size=app_settings.FILE_DEFAULT_CHUNK_SIZE,
        )
    except Exception as e:
        logger.error(f"Error while uploading file: {e}")
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.FILE_UPLOAD_FAILED.value},
        )

    asset_model = await request.app.AssetModel.create_instance(
        db_client=request.app.db_client
    )

    file_data = {
        "filename": file.filename,
        "size": file.size,
        "headers": dict(file.headers),
        "content_type": file.content_type,
    }

    asset_resource = request.app.Asset(
        asset_project_id=project.project_id,
        asset_type=AssetTypeEnum.FILE.value,
        asset_name=file_id,
        asset_size=file.size,
        asset_config=file_data
    )
    asset_record = await asset_model.create_asset(asset=asset_resource)

    return JSONResponse(
        content={
            "signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
            "file_id": str(asset_record.asset_name),
        }
    )


# ───────────────────────────── Chunking info ─────────────────────────────

@data_router.get("/chunking/strategies")
async def list_chunking_strategies(app_settings: Settings = Depends(get_settings)):
    return {
        "default": app_settings.CHUNKING_STRATEGY,
        "strategies": ChunkerFactory(app_settings).available(),
    }


# ───────────────────────────── Process ─────────────────────────────

class FileProcessingRequest(BaseModel):
    file_id: Optional[str] = None
    # Literal makes FastAPI reject unknown values with a 422 automatically
    pdf_handling_strategy: Optional[Literal["Unstructured", "PyMuPDF"]] = None
    chunking_strategy: Optional[str] = None      # falls back to CHUNKING_STRATEGY
    base_strategy: Optional[str] = None          # only for CONTEXTUAL
    chunk_size: Optional[int] = None             # falls back to settings
    overlap_size: Optional[int] = None
    hierarchy_sizes: Optional[List[int]] = None  # only for HIERARCHICAL
    do_reset: Optional[int] = 0


@data_router.post("/process")
async def process_endpoint(
    request: Request,
    project_id: str,
    process_request: FileProcessingRequest,
    app_settings: Settings = Depends(get_settings),
):
    do_reset = process_request.do_reset
    pdf_strategy = process_request.pdf_handling_strategy

    project_model = await request.app.ProjectModel.create_instance(
        db_client=request.app.db_client
    )
    project = await project_model.get_project_or_create_one(project_id=project_id)

    asset_model = await request.app.AssetModel.create_instance(
        db_client=request.app.db_client
    )

    # ── which files to process ──
    project_files_ids = {}
    asset_record = None
    if process_request.file_id:
        asset_record = await asset_model.get_asset_record_by_id_and_name(
            asset_project_id=project.project_id,
            asset_name=process_request.file_id,
        )
        if asset_record is None:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"signal": ResponseSignal.FILE_ID_ERROR.value},
            )

        project_files_ids = {asset_record.id: asset_record.asset_name}
    else:
        project_files = await asset_model.get_all_project_assets(
            asset_project_id=project.project_id,
            asset_type=AssetTypeEnum.FILE.value,
        )
        project_files_ids = {record.id: record.asset_name for record in project_files}
    if len(project_files_ids) == 0:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.NO_FILES_ERROR.value},
        )

    process_controller = ProcessController(
        project_id=project_id,
        storage_client=request.app.storage_client,
    )
    summarizer = None
    if pdf_strategy == "Unstructured":
        vision = request.app.generation_client        # must be a vision-capable model
        tp = request.app.template_parser

        summarizer = ImageSummarizer(
            call_fn=lambda jpeg, prompt: vision.generate_text(
                message=prompt, chat_history=[], images=[jpeg],
                max_output_tokens=600, temperature=0.0,
            ),
            prompt_fn=lambda title, caption, context: tp.get(
                "rag", "image_summary_prompt",
                {"title": title, "caption": caption, "context": context},
            ),
        )

    # Unstructured chunks PDFs itself, so those files skip the chunker
    def uses_unstructured(file_name: str) -> bool:
        return (
            pdf_strategy == "Unstructured"
            and process_controller.get_file_extension(file_name) == ProcessingEnum.PDF.value
        )

    # ── build the chunker only if at least one file needs it ──
    needs_chunker = any(not uses_unstructured(name) for name in project_files_ids.values())

    chunker = None
    if needs_chunker:
        embedding_client = request.app.chunking_embedding_client
        generation_client = request.app.chunking_generation_client

        def generate(prompt: str):
            # always pass a fresh chat_history: OpenAIProvider appends to it
            return generation_client.generate_text(
                message=prompt, chat_history=[], max_output_tokens=150, temperature=0.0
            )

        factory = ChunkerFactory(
            app_settings,
            embed_fn=lambda t: embedding_client.embed_text(
                text=t, document_type=DocumentTypeEnum.DOCUMENT.value
            ),
            generate_fn=generate,
        )

        try:
            chunker = factory.create(
                strategy=process_request.chunking_strategy,
                chunk_size=process_request.chunk_size,
                chunk_overlap=process_request.overlap_size,
                hierarchy_sizes=process_request.hierarchy_sizes,
                base_strategy=process_request.base_strategy,
            )
        except ValueError as e:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "signal": ResponseSignal.CHUNKING_CONFIG_ERROR.value,
                    "detail": str(e),
                },
            )

    chunk_model = await request.app.DataChunkModel.create_instance(
        db_client=request.app.db_client
    )

    if do_reset == 1:
        if process_request.file_id:
            _ = await chunk_model.delete_chunks_by_asset_id(asset_id=asset_record.id)
        else:
            _ = await chunk_model.delete_chunks_by_project_id(project_id=project.project_id)

    no_records = 0
    no_files = 0

    for asset_id, file_id in project_files_ids.items():

        # 1. load the file (local disk or S3, depending on STORAGE_BACKEND)
        try:
            file_content = await process_controller.get_file_content(
                file_id=file_id,
                project_id=project_id,
                pdf_handling_startegy=pdf_strategy,   # spelling matches ProcessController
                summarize_image=summarizer,
            )
        except FileNotFoundError:
            logger.error(f"File not found in storage: {file_id}")
            continue
        except Exception:
            logger.exception(f"Error while reading file {file_id}")   # full traceback
            continue

        if file_content is None:
            logger.error(f"Unsupported or unreadable file: {file_id}")
            continue

        # 2. chunk it (Unstructured PDFs come back already chunked)
        if uses_unstructured(file_id):
            file_chunks = file_content
        else:
            try:
                # off the event loop: chunkers are synchronous
                file_chunks = await asyncio.to_thread(
                    process_controller.process_file_content,
                    file_content=file_content,
                    chunker=chunker,
                )
            except RuntimeError as e:  # e.g. contextualization failed for every chunk
                logger.error(f"Chunking failed for {file_id}: {e}")
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "signal": ResponseSignal.PROCESSING_FAILED.value,
                        "detail": str(e),
                    },
                )

        if not file_chunks:
            logger.error(f"No chunks produced for {file_id}")
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"signal": ResponseSignal.PROCESSING_FAILED.value},
            )

        # 3. save the chunks
        file_chunks_records = [
            request.app.DataChunk(
                chunk_text=chunk.page_content,
                chunk_metadata=chunk.metadata,
                chunk_order=i + 1,
                chunk_project_id=project.project_id,
                chunk_asset_id=asset_id,
            )
            for i, chunk in enumerate(file_chunks)
        ]

        no_records += await chunk_model.insert_many_chunks(chunks=file_chunks_records)
        no_files += 1

    return JSONResponse(
        content={
            "signal": ResponseSignal.PROCESSING_SUCCESS.value,
            "inserted_chunks": no_records,
            "processed_files": no_files,
            "chunking_strategy": chunker.name if chunker else "Unstructured Chunking By Title",
            "pdf_handling_strategy": pdf_strategy,
        }
    )