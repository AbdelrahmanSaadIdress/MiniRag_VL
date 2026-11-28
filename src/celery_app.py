from celery import Celery
from helpers.config import get_settings

from motor.motor_asyncio import AsyncIOMotorClient
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv
load_dotenv()

from helpers import get_settings

from stores.storage.StorageProviderFactory import StorageProviderFactory

from models.DBProviderFactory import DBProviderFactory
from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from stores.llm.templates import TemplateParser

import logging 
logger = logging.getLogger("celery")
app_settings = get_settings()

async def get_setup_utils():
    # ===== Startup Logic =====
    logger.info("Application is starting...")

    # storage client (local disk or S3/MinIO)
    storage_client = StorageProviderFactory(app_settings).create(
        provider_name=app_settings.STORAGE_BACKEND
    )
    await storage_client.connect()

    db_provider_factory = DBProviderFactory(app_settings)
    db_client, ProjectModel, DataChunkModel, AssetModel, Project, DataChunk, Asset = db_provider_factory.create(provider=app_settings.DB_PROVIDER)
    SessionModel, QuestionModel, ChatSession, ChatQuestion = db_provider_factory.create_chat_models(provider=app_settings.DB_PROVIDER)
    EvalRunModel, EvalRun = db_provider_factory.create_eval_models(provider=app_settings.DB_PROVIDER)


    llm_provider_factory = LLMProviderFactory(app_settings)
    vectordb_provider_factory = VectorDBProviderFactory(app_settings)

    # Chunking generation client
    chunking_generation_client = llm_provider_factory.create(
        provider=app_settings.GENERATION_BACKEND,
        default_input_max_characters=app_settings.CHUNKING_INPUT_DAFAULT_MAX_CHARACTERS,
        default_generation_max_output_tokens=app_settings.CHUNKING_GENERATION_DAFAULT_MAX_TOKENS,
        default_generation_temperature=app_settings.CHUNKING_GENERATION_DAFAULT_TEMPERATURE
    )
    chunking_generation_client.set_generation_model(model_id = app_settings.CHUNKING_GENERATION_MODEL_ID)

    # Chunking embedding client
    chunking_embedding_client = llm_provider_factory.create(
        provider=app_settings.EMBEDDING_BACKEND,
    )
    chunking_embedding_client.set_embedding_model(model_id=app_settings.CHUNKING_EMBEDDING_MODEL_ID,
                                            embedding_size=app_settings.CHUNKING_EMBEDDING_MODEL_SIZE)
    
    
    # generation client
    generation_client = llm_provider_factory.create(
        provider=app_settings.GENERATION_BACKEND,
        default_input_max_characters=app_settings.INPUT_DAFAULT_MAX_CHARACTERS,
        default_generation_max_output_tokens=app_settings.GENERATION_DAFAULT_MAX_TOKENS,
        default_generation_temperature=app_settings.GENERATION_DAFAULT_TEMPERATURE
        )
    generation_client.set_generation_model(model_id = app_settings.GENERATION_MODEL_ID)

    # embedding client
    embedding_client = llm_provider_factory.create(provider=app_settings.EMBEDDING_BACKEND)
    embedding_client.set_embedding_model(model_id=app_settings.EMBEDDING_MODEL_ID,
                                            embedding_size=app_settings.EMBEDDING_MODEL_SIZE)

    eval_llm_client = llm_provider_factory.create(
        provider=app_settings.GENERATION_BACKEND,
        default_generation_max_output_tokens=2000,
        default_generation_temperature=0.0
        )
    eval_llm_client.set_generation_model(model_id = app_settings.EVAL_LLM_MODEL_ID)
    

    # vector db client
    vectordb_client = vectordb_provider_factory.create(
        provider_name=app_settings.VECTOR_DB_BACKEND,
        db_client=db_client
    )
    await vectordb_client.connect()

    template_parser = TemplateParser(language=app_settings.TEMPLATE_LANGUAGE, default_language=app_settings.TEMPLATE_DEFAULT_LANGUAGE)

    return (
        storage_client, 
        
        db_provider_factory, db_client,
        ProjectModel, DataChunkModel, AssetModel,
        Project, DataChunk, Asset,
        SessionModel, QuestionModel, ChatSession, ChatQuestion,
        EvalRunModel, EvalRun,

        chunking_generation_client, chunking_embedding_client,
        generation_client, embedding_client,
        eval_llm_client, 

        vectordb_client, template_parser
    )

# Create Celery application instance
# inside include we will put the file which contain the task
celery_app = Celery(
    "minirag",
    broker=app_settings.CELERY_BROKER_URL,
    backend=app_settings.CELERY_RESULT_BACKEND,
    include=[
        "tasks.file_processing",
        "tasks.file_indexing",
        "tasks.file_process_then_index",
        "tasks.maintenance",
    ]
)

# Configure Celery with essential settings
celery_app.conf.update(
    task_serializer=app_settings.CELERY_TASK_SERIALIZER,
    result_serializer=app_settings.CELERY_TASK_SERIALIZER,
    accept_content=[
        app_settings.CELERY_TASK_SERIALIZER
    ],

    # Task safety - Late acknowledgment prevents task loss on worker crash
    task_acks_late=app_settings.CELERY_TASK_ACKS_LATE,

    # Time limits - Prevent hanging tasks
    task_time_limit=app_settings.CELERY_TASK_TIME_LIMIT,

    # Result backend - Store results for status tracking
    task_ignore_resul=False,
    result_expires=3600,

    # Worker settings
    worker_concurrency=app_settings.CELERY_WORKER_CONCURRENCY,

    # Connection settings for better reliability
    broker_connection_retry_on_startup=True,
    broker_connection_retry=True,
    broker_connection_max_retries=10,
    worker_cancel_long_running_tasks_on_connection_loss=True,

    task_routes={
        "tasks.file_processing.process_endpoint_task": {"queue": "file_processing_queue"},
        "tasks.file_indexing.indexing_endpoint_task": {"queue": "file_indexing_queue"},
        "tasks.file_process_then_index.process_and_push_workflow": {"queue": "process_and_push_queue"},
        "tasks.maintenance.clean_celery_executions_table": {"queue": "default"},
    },

    beat_schedule={
        'cleanup-old-task-records': {
            'task': "tasks.maintenance.clean_celery_executions_table",
            'schedule': 10,
            'args': ()
        }
    },

    timezone='UTC',

)

celery_app.conf.task_default_queue = "default"