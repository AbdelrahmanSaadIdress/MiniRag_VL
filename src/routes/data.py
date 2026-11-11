from fastapi import APIRouter, Depends, UploadFile, status, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import aiofiles
import os
import logging

from helpers import get_settings, Settings
from controllers import DataController, ProcessController, ProjectController
from models.enums import ResponseSignal
from models.enums.AssetTypeEnum import AssetTypeEnum

data_router = APIRouter(
    prefix = "/api/v1",
    tags= ["data"],
)
logger = logging.getLogger("uvicorn.error")
@data_router.post("/data")
async def upload_file(
    request: Request,
    project_id: str, file: UploadFile,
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
    asset_resource = request.app.Asset(
        asset_project_id=project.id,
        asset_type=AssetTypeEnum.FILE.value,
        asset_name=file_id,
        asset_size=file.size,
    )
    asset_record = await asset_model.create_asset(asset=asset_resource)

    return JSONResponse(
        content={
            "signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
            "file_id": str(asset_record.asset_name),
        }
    )

class FileProcessingRequest(BaseModel):
    file_id: str = None
    chunk_size: Optional[int] = 100
    overlap_size: Optional[int] = 20
    do_reset: Optional[int] = 0

@data_router.post("/process")
async def process_endpoint(request: Request, project_id: str, process_request: FileProcessingRequest):

    chunk_size = process_request.chunk_size
    overlap_size = process_request.overlap_size
    do_reset = process_request.do_reset

    project_model = await request.app.ProjectModel.create_instance(
        db_client=request.app.db_client
    )

    project = await project_model.get_project_or_create_one(
        project_id=project_id
    )

    asset_model = await request.app.AssetModel.create_instance(
            db_client=request.app.db_client
        )

    project_files_ids = {}
    if process_request.file_id:
        asset_record = await asset_model.get_asset_record_by_id_and_name(
            asset_project_id=project.id,
            asset_name=process_request.file_id,
        )

        if asset_record is None:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "signal": ResponseSignal.FILE_ID_ERROR.value,
                }
            )

        project_files_ids = {asset_record.id: asset_record.asset_name}
    
    else:
        

        project_files = await asset_model.get_all_project_assets(
            asset_project_id=project.id,
            asset_type=AssetTypeEnum.FILE.value,
        )

        project_files_ids = {
            record.asset_id: record.asset_name
            for record in project_files
        }

    if len(project_files_ids) == 0:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": ResponseSignal.NO_FILES_ERROR.value,
            }
        )
    
    process_controller = ProcessController(
        project_id=project_id,
        storage_client=request.app.storage_client,
    )

    no_records = 0
    no_files = 0

    chunk_model = await request.app.DataChunkModel.create_instance(
                        db_client=request.app.db_client
                    )

    if do_reset == 1:
        _ = await chunk_model.delete_chunks_by_project_id(
            project_id=project.id
        )

    for asset_id, file_id in project_files_ids.items():

        try:
            file_content = await process_controller.get_file_content(file_id=file_id)
        except FileNotFoundError:
            logger.error(f"File not found in storage: {file_id}")
            continue


        if file_content is None:
            logger.error(f"Unsupported or unreadable file: {file_id}")
            continue

        file_chunks = process_controller.process_file_content(
            file_content=file_content,
            file_id=file_id,
            chunk_size=chunk_size,
            overlap_size=overlap_size
        )

        if file_chunks is None or len(file_chunks) == 0:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "signal": ResponseSignal.PROCESSING_FAILED.value
                }
            )

        file_chunks_records = [
            request.app.DataChunk(
                chunk_text=chunk.page_content,
                chunk_metadata=chunk.metadata,
                chunk_order=i+1,
                chunk_project_id=project.id,
                chunk_asset_id=asset_id
            )
            for i, chunk in enumerate(file_chunks)
        ]

        no_records += await chunk_model.insert_many_chunks(chunks=file_chunks_records)
        no_files += 1

    return JSONResponse(
        content={
            "signal": ResponseSignal.PROCESSING_SUCCESS.value,
            "inserted_chunks": no_records,
            "processed_files": no_files
        }
    )