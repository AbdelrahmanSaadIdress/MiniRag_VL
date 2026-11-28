from celery_app import celery_app, get_setup_utils
from helpers.config import get_settings
import asyncio
from utils.idempotency_manager import IdempotencyManager

import logging
logger = logging.getLogger(__name__)

@celery_app.task(
                bind=True, name="tasks.maintenance.clean_celery_executions_table",
                autoretry_for=(Exception,),
                retry_kwargs={'max_retries': 3, 'countdown': 60}
                )
def clean_celery_executions_table(self):

    return asyncio.run(
        _clean_celery_executions_table(self)
    )

async def _clean_celery_executions_table(task_instance):

    db_engine, vectordb_client = None, None
    
    try:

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
        idempotency_manager = IdempotencyManager(db_client, db_engine)

        logger.warning(f"cleaning !!!")
        _ = await idempotency_manager.cleanup_old_tasks(5)

        return True

    except Exception as e:
        logger.error(f"Task failed: {str(e)}")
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
