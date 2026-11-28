from celery_app import celery_app, get_setup_utils
from utils.idempotency_manager import IdempotencyManager

import asyncio
import logging

from helpers import get_settings, Settings
from controllers import  ProcessController
from models.enums import ResponseSignal, ProcessingEnum
from models.enums.AssetTypeEnum import AssetTypeEnum
from chunking import ChunkerFactory
from stores.llm.LLMEnums import DocumentTypeEnum
from loading import ImageSummarizer

logger = logging.getLogger(__name__)

@celery_app.task(
                bind=True, name="tasks.file_processing.process_endpoint_task",
                autoretry_for=(Exception,),
                retry_kwargs={'max_retries': 4, 'countdown': 60}
            )
def process_endpoint_task(self, project_id,
            file_id, pdf_handling_strategy, chunking_strategy,
            base_strategy, chunk_size,             
            overlap_size, hierarchy_sizes, do_reset):
    return asyncio.run(
        _process_endpoint_task(self, project_id, file_id, pdf_handling_strategy, chunking_strategy,
                    base_strategy, chunk_size, overlap_size, hierarchy_sizes, do_reset)
    )


async def _process_endpoint_task(task_instance, project_id,
            file_id, pdf_handling_strategy, chunking_strategy,
            base_strategy, chunk_size,             
            overlap_size, hierarchy_sizes, do_reset):
    (
    storage_client, db_provider_factory, db_client,
    ProjectModel, DataChunkModel, AssetModel,
    Project, DataChunk, Asset,
    SessionModel, QuestionModel, ChatSession, ChatQuestion,
    EvalRunModel, EvalRun,
    chunking_generation_client, chunking_embedding_client,
    generation_client, embedding_client,
    eval_llm_client, vectordb_client, template_parser
    ) = await get_setup_utils()
    # Create idempotency manager
    idempotency_manager = IdempotencyManager(db_client)
    task_record = None
    try:
        # Define task arguments for idempotency check
        task_args = {
            "project_id": project_id,
            "file_id ": file_id,
            "pdf_handling_strategy":pdf_handling_strategy,
            "chunking_strategy":chunking_strategy,
            "base_strategy":base_strategy,
            "chunk_size": chunk_size,             
            "overlap_size": overlap_size,
            "hierarchy_sizes": hierarchy_sizes,
            "do_reset": do_reset
        }
        task_name = "tasks.file_processing.process_endpoint_task"
        app_settings = get_settings()

        # Check if task should execute (600 seconds = 10 minutes timeout)
        should_execute, existing_task = await idempotency_manager.should_execute_task(
            task_name=task_name,
            task_args=task_args,
            celery_task_id=task_instance.request.id,
            task_time_limit=app_settings.CELERY_TASK_TIME_LIMIT
        )
        if not should_execute:  # Either finished (no need to redo it) or currently processed (wait some times)
            logger.warning(f"Can not handle th task | status: {existing_task.status}")
            return existing_task.result

        task_record = None
        if existing_task:
            # Update existing task with new celery task ID
            await idempotency_manager.update_task_status(
                execution_id=existing_task.execution_id,
                status='PENDING'
            )
            task_record = existing_task
        else:
            # Create new task record
            task_record = await idempotency_manager.create_task_record(
                task_name=task_name,
                task_args=task_args,
                celery_task_id=task_instance.request.id
            )

        # Update status to STARTED
        await idempotency_manager.update_task_status(
            execution_id=task_record.execution_id,
            status='STARTED'
        )
        task_instance.update_state(state="STARTED")

        do_reset = do_reset
        pdf_strategy = pdf_handling_strategy
    
        project_model = await ProjectModel.create_instance(
            db_client=db_client
        )
        project = await project_model.get_project_or_create_one(project_id=project_id)
    
        asset_model = await AssetModel.create_instance(
            db_client=db_client
        )
        await idempotency_manager.update_task_status(
            execution_id=task_record.execution_id,
            status='PROGRESS'
        )
        task_instance.update_state(state="PROGRESS")
        # ── which files to process ──
        project_files_ids = {}
        asset_record = None
        if file_id:
            asset_record = await asset_model.get_asset_record_by_id_and_name(
                asset_project_id=project.project_id,
                asset_name=file_id,
            )
            if asset_record is None:
                raise Exception(f"{ResponseSignal.FILE_ID_ERROR.value}")
                
            project_files_ids = {asset_record.id: asset_record.asset_name}
        else:
            project_files = await asset_model.get_all_project_assets(
                asset_project_id=project.project_id,
                asset_type=AssetTypeEnum.FILE.value,
            )
            project_files_ids = {record.id: record.asset_name for record in project_files}
        if len(project_files_ids) == 0:
            raise Exception(f"{ResponseSignal.NO_FILES_ERROR.value}")
            
        process_controller = ProcessController(
                project_id=project_id,
                storage_client=storage_client,
        )
        summarizer = None
        if pdf_strategy == "Unstructured":
            vision = generation_client        # must be a vision-capable model
            tp = template_parser
    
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
            embedding_client = chunking_embedding_client
            generation_client = chunking_generation_client
    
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
                    strategy=chunking_strategy,
                    chunk_size=chunk_size,
                    chunk_overlap=overlap_size,
                    hierarchy_sizes=hierarchy_sizes,
                    base_strategy=base_strategy,
                )
            except ValueError as e:
                raise Exception(f"{ResponseSignal.CHUNKING_CONFIG_ERROR.value}")

        chunk_model = await DataChunkModel.create_instance(
            db_client=db_client
        )
    
        if do_reset == 1:
            if file_id:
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
                    raise Exception(f"{ResponseSignal.CHUNKING_CONFIG_ERROR.value}")
            if not file_chunks:
                logger.error(f"No chunks produced for {file_id}")
                raise Exception(f"{ResponseSignal.PROCESSING_FAILED.value}")

            # 3. save the chunks
            file_chunks_records = [
                DataChunk(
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
        result = {
                "signal": ResponseSignal.PROCESSING_SUCCESS.value,
                "inserted_chunks": no_records,
                "processed_files": no_files,
                "chunking_strategy": chunker.name if chunker else "Unstructured Chunking By Title",
                "pdf_handling_strategy": pdf_strategy,
                "project_id": project_id,
                "do_reset": do_reset,
            }
        await idempotency_manager.update_task_status(
            task_record.execution_id, "SUCCESS", 
            result=result
        )
        return result

    except Exception as e:
        logger.error(f"Task failed: {str(e)}")
        if task_record:
            await idempotency_manager.update_task_status(
                task_record.execution_id, "FAILURE", result={"error": str(e)}
            )
        raise
    finally:
        try:
            if storage_client:
                await storage_client.disconnect()
            if db_provider_factory:
                await db_provider_factory.close()
            if vectordb_client:
                await vectordb_client.disconnect()
        except Exception as e:
            logger.error(f"Task failed while cleaning: {str(e)}")
