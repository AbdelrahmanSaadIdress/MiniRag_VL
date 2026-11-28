from celery_app import celery_app, get_setup_utils
from utils.idempotency_manager import IdempotencyManager

import asyncio
import logging

from helpers import get_settings, Settings

from chunking.utils import pick_ancestor_id
from controllers import RAGController, RouterController, HistoryController, ChatController
from models.enums import ResponseSignal
from graph import GraphExtractor, index_chunks_into_graph
from stores.graphdb import GraphDBProviderFactory


logger = logging.getLogger(__name__)

@celery_app.task(
                bind=True, name="tasks.file_indexing.indexing_endpoint_task",
                autoretry_for=(Exception,),
                retry_kwargs={'max_retries': 4, 'countdown': 60}
            )
def indexing_endpoint_task(self, project_id, file_id, do_reset):
    return asyncio.run(
        _indexing_endpoint_task(self, project_id, file_id, do_reset)
    )



def _build_controller(vectordb_client, generation_client, embedding_client, template_parser ) -> RAGController:
    return RAGController(
        vectordb_client=vectordb_client,
        generation_client=generation_client,
        embedding_client=embedding_client,
        template_parser=template_parser,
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



async def _indexing_endpoint_task(task_instance, project_id, file_id, do_reset):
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
            "do_reset": do_reset
        }
        task_name = "tasks.file_indexing.indexing_endpoint_task"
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
    
        project_model = await ProjectModel.create_instance(
            db_client=db_client
        )
        chunk_model = await DataChunkModel.create_instance(
                db_client=db_client
        )
        await idempotency_manager.update_task_status(
                    execution_id=task_record.execution_id,
                    status='PROGRESS'
        )
        task_instance.update_state(state="PROGRESS")

        project = await project_model.get_project_or_create_one(project_id=project_id)
    
        if not project:
            raise Exception(f"{ResponseSignal.PROJECT_NOT_FOUND_ERROR.value}")
        
        # ── resolve the file (same behaviour as /process) ──
        asset_record = None
        if file_id:
            asset_model = await AssetModel.create_instance(
                db_client=db_client
            )
            asset_record = await asset_model.get_asset_record_by_id_and_name(
                asset_project_id=project.project_id,
                asset_name=file_id,
            )
            if asset_record is None:
                raise Exception(f"{ResponseSignal.FILE_ID_ERROR.value}")

        rag_controller = _build_controller(vectordb_client, generation_client, embedding_client, template_parser)
        levels_up = app_settings.RETRIEVAL_PARENT_LEVELS_UP
        graph_client, extractor = None, None
        if app_settings.GRAPH_ENABLED:
            graph_client = GraphDBProviderFactory(app_settings).create()
            await graph_client.connect()
            extractor = GraphExtractor(
                generate_fn=lambda p: chunking_generation_client.generate_text(
                    message=p, chat_history=[], max_output_tokens=800, temperature=0.0),
                template_parser=template_parser,
                max_chars=app_settings.GRAPH_EXTRACTION_MAX_CHARS,
            )

        rag_controller = RAGController(
            vectordb_client=vectordb_client, generation_client=generation_client,
            embedding_client=embedding_client, template_parser=template_parser,
            graph_client=graph_client,
        )
        
        # ── reset ──
        if do_reset:
            if asset_record:
                await rag_controller.delete_asset_vectors(project=project, asset_id=asset_record.id, chunk_model=chunk_model)
            else:
                await rag_controller.reset_vector_db_collection(project=project)

        # ── page through the right chunks ──
        def fetch(page_no):
            if asset_record:
                return chunk_model.get_asset_chunks(asset_id=asset_record.id, page_no=page_no)
            return chunk_model.get_project_chunks(project_id=project.project_id, page_no=page_no)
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
                raise Exception(f"{ResponseSignal.INSERT_INTO_VECTORDB_ERROR.value}")
            inserted += len(leaves)
            if graph_client is not None:
                await index_chunks_into_graph(
                    graph_client, extractor, project.project_id, leaves,
                    app_settings.GRAPH_EXTRACTION_MAX_WORKERS,
                )
        
        await project_model.bump_index_version(project.project_id)

        result = {
                "signal": ResponseSignal.INSERT_INTO_VECTORDB_SUCCESS.value,
                "inserted_items_count": inserted,
                "file_id": file_id if file_id else "ALL THE FILE IN THE PROJECT",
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
            if graph_client:
                await graph_client.disconnect()
        except Exception as e:
            logger.error(f"Task failed while cleaning: {str(e)}")
