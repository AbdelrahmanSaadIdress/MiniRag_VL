import logging

from fastapi import APIRouter, Depends, UploadFile, status, Request
from fastapi.responses import JSONResponse

from helpers import get_settings, Settings
from controllers import DataController
from models.enums import ResponseSignal
from models.enums.AssetTypeEnum import AssetTypeEnum
from .data import FileProcessingRequest
from .rag import PushRequest


from tasks.file_processing import process_endpoint_task
from tasks.file_indexing import indexing_endpoint_task
from tasks.file_process_then_index import process_and_push_workflow

triggers_router = APIRouter(
    prefix = "/api/v1/triggers",
    tags= ["tasks_triggers"],
)
logger = logging.getLogger("uvicorn.error")


@triggers_router.post("/upload_and_process")
async def upload_file_and_process(
    request: Request,
    project_id: str,
    file: UploadFile,
    process_request: FileProcessingRequest,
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

    task = process_endpoint_task.delay(
            project_id=project_id,
            file_id = process_request.file_id,
            pdf_handling_strategy=process_request.pdf_handling_strategy,
            chunking_strategy=process_request.chunking_strategy,
            base_strategy=process_request.base_strategy,
            chunk_size= process_request.chunk_size,             
            overlap_size= process_request.overlap_size,
            hierarchy_sizes= process_request.hierarchy_sizes,
            do_reset= process_request.do_reset
        )

    return JSONResponse(
        content={
            "signal": f"""
{ResponseSignal.FILE_UPLOAD_SUCCESS.value}\n
{ResponseSignal.PROCESSING_SUCCESS.value}
""",
            "file_id": str(asset_record.asset_name),
            "task_info":{
                    "success":True,
                    "task_id":task.id
                }
        }
    )

@triggers_router.post("/process_trigger")
async def process_endpoint(
    project_id: str,
    process_request: FileProcessingRequest,
):
    task = process_endpoint_task.delay(
        project_id=project_id,
        file_id = process_request.file_id,
        pdf_handling_strategy=process_request.pdf_handling_strategy,
        chunking_strategy=process_request.chunking_strategy,
        base_strategy=process_request.base_strategy,
        chunk_size= process_request.chunk_size,             
        overlap_size= process_request.overlap_size,
        hierarchy_sizes= process_request.hierarchy_sizes,
        do_reset= process_request.do_reset
    )
    return {
        "success":True,
        "task_id":task.id
    }

@triggers_router.post("/index_trigger")
async def index_endpoint(
    project_id: str,
    push_request: PushRequest,
):
    task = indexing_endpoint_task.delay(
        project_id=project_id,
        file_id = push_request.file_id,
        do_reset= push_request.do_reset
    )
    return {
        "success":True,
        "task_id":task.id
    }


@triggers_router.post("/process_and_index_trigger")
async def process_and_index_endpoint(
    request: Request,
    project_id: str,
    process_request: FileProcessingRequest,
    app_settings: Settings = Depends(get_settings),
):
    task = process_and_push_workflow.delay(
        project_id=project_id,
        file_id = process_request.file_id,
        pdf_handling_strategy=process_request.pdf_handling_strategy,
        chunking_strategy=process_request.chunking_strategy,
        base_strategy=process_request.base_strategy,
        chunk_size= process_request.chunk_size,             
        overlap_size= process_request.overlap_size,
        hierarchy_sizes= process_request.hierarchy_sizes,
        do_reset= process_request.do_reset
    )
    return {
        "success":True,
        "task_id":task.id
    }


@triggers_router.post("/upload_and_process_and_index")
async def upload_file_and_process_and_index(
    request: Request,
    project_id: str,
    file: UploadFile,
    process_request: FileProcessingRequest,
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

    task = process_and_push_workflow.delay(
            project_id=project_id,
            file_id = process_request.file_id,
            pdf_handling_strategy=process_request.pdf_handling_strategy,
            chunking_strategy=process_request.chunking_strategy,
            base_strategy=process_request.base_strategy,
            chunk_size= process_request.chunk_size,             
            overlap_size= process_request.overlap_size,
            hierarchy_sizes= process_request.hierarchy_sizes,
            do_reset= process_request.do_reset
        )
    

    return JSONResponse(
        content={
            "signal": f"""
{ResponseSignal.FILE_UPLOAD_SUCCESS.value}\n
{ResponseSignal.PROCESSING_SUCCESS.value}\n
{ResponseSignal.INSERT_INTO_VECTORDB_SUCCESS.value}
""",
            "file_id": str(asset_record.asset_name),
            "task_info":{
                    "success":True,
                    "task_id":task.id
                }
        }
    )

