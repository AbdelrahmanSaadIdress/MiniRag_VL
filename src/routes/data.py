from fastapi import APIRouter, Depends, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import aiofiles

import logging


from helpers import get_settings, Settings
from models.enums import ResponseSignal
from controllers import DataController, ProcessController, ProjectController

data_router = APIRouter(
    prefix = "/api/v1",
    tags= ["data"],
)
logger = logging.getLogger("uvicorn.error")

@data_router.post("/data")
async def upload_file(project_id:str, file: UploadFile,
                    app_settings:Settings=Depends(get_settings)):

    data_controller = DataController()
    is_valid, response_signal = data_controller.validate_uploaded_file(file)
    if not is_valid:
        logger.error(f"File validation failed: {response_signal.value}")
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"message": response_signal.value}
        )

    project_path = ProjectController().get_project_path(project_id)

    file_path, file_id = data_controller.generate_unique_file_path(
        orig_file_name=file.filename,
        project_id=project_id
    )

    try:
        async with aiofiles.open(file_path, "wb") as f:
            while chunk := await file.read(app_settings.FILE_DEFAULT_CHUNK_SIZE):
                await f.write(chunk)
    except Exception as e:

        logger.error(f"Error while uploading file: {e}")

        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": ResponseSignal.FILE_UPLOAD_FAILED.value
            }
        )

    return JSONResponse(
            content={
                "signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
                "file_id": file_id
            }
        )
    


class FileProcessingRequest(BaseModel):
    file_id: str
    chunk_size: Optional[int] = 100
    overlap_size: Optional[int] = 20
    do_reset: Optional[int] = 0

@data_router.post("/process")
async def process_endpoint(project_id: str, process_request: FileProcessingRequest):

    file_id = process_request.file_id
    chunk_size = process_request.chunk_size
    overlap_size = process_request.overlap_size

    process_controller = ProcessController(project_id=project_id)

    file_content = process_controller.get_file_content(file_id=file_id)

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

    return file_chunks