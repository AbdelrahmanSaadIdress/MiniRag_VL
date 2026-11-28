from fastapi import FastAPI
from contextlib import asynccontextmanager

from motor.motor_asyncio import AsyncIOMotorClient
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv
load_dotenv()

from helpers import get_settings
from routes.welcome import welcome_router
from routes.data import data_router
from routes.rag import rag_router
from routes.eval import eval_router
from routes.tasks_triggers import triggers_router

from stores.storage.StorageProviderFactory import StorageProviderFactory

from models.DBProviderFactory import DBProviderFactory
from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from stores.graphdb import GraphDBProviderFactory
from stores.llm.templates import TemplateParser

from utils.metrices import setup_metrics

import logging 
logger = logging.getLogger("uvicorn")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ===== Startup Logic =====
    logger.info("Application is starting...")
    app_settings = get_settings()

    # storage client (local disk or S3/MinIO)
    app.storage_client = StorageProviderFactory(app_settings).create(
        provider_name=app_settings.STORAGE_BACKEND
    )
    await app.storage_client.connect()

    app.db_provider_factory = DBProviderFactory(app_settings)
    app.db_client, app.ProjectModel, app.DataChunkModel, app.AssetModel, app.Project, app.DataChunk, app.Asset = app.db_provider_factory.create(provider=app_settings.DB_PROVIDER)
    app.SessionModel, app.QuestionModel, app.ChatSession, app.ChatQuestion = app.db_provider_factory.create_chat_models(provider=app_settings.DB_PROVIDER)
    app.EvalRunModel, app.EvalRun = app.db_provider_factory.create_eval_models(provider=app_settings.DB_PROVIDER)

    llm_provider_factory = LLMProviderFactory(app_settings)
    vectordb_provider_factory = VectorDBProviderFactory(app_settings)
    # graph db client (optional)
    app.graph_client = None
    if app_settings.GRAPH_ENABLED:
        app.graph_client = GraphDBProviderFactory(app_settings).create()
        await app.graph_client.connect()

    # Chunking generation client
    app.chunking_generation_client = llm_provider_factory.create(
        provider=app_settings.GENERATION_BACKEND,
        default_input_max_characters=app_settings.CHUNKING_INPUT_DAFAULT_MAX_CHARACTERS,
        default_generation_max_output_tokens=app_settings.CHUNKING_GENERATION_DAFAULT_MAX_TOKENS,
        default_generation_temperature=app_settings.CHUNKING_GENERATION_DAFAULT_TEMPERATURE
    )
    app.chunking_generation_client.set_generation_model(model_id = app_settings.CHUNKING_GENERATION_MODEL_ID)

    # Chunking embedding client
    app.chunking_embedding_client = llm_provider_factory.create(
        provider=app_settings.EMBEDDING_BACKEND,
    )
    app.chunking_embedding_client.set_embedding_model(model_id=app_settings.CHUNKING_EMBEDDING_MODEL_ID,
                                            embedding_size=app_settings.CHUNKING_EMBEDDING_MODEL_SIZE)
    
    
    # generation client
    app.generation_client = llm_provider_factory.create(
        provider=app_settings.GENERATION_BACKEND,
        default_input_max_characters=app_settings.INPUT_DAFAULT_MAX_CHARACTERS,
        default_generation_max_output_tokens=app_settings.GENERATION_DAFAULT_MAX_TOKENS,
        default_generation_temperature=app_settings.GENERATION_DAFAULT_TEMPERATURE
        )
    app.generation_client.set_generation_model(model_id = app_settings.GENERATION_MODEL_ID)

    # embedding client
    app.embedding_client = llm_provider_factory.create(provider=app_settings.EMBEDDING_BACKEND)
    app.embedding_client.set_embedding_model(model_id=app_settings.EMBEDDING_MODEL_ID,
                                            embedding_size=app_settings.EMBEDDING_MODEL_SIZE)

    # Eval generation client
    app.eval_llm_client = llm_provider_factory.create(
        provider=app_settings.GENERATION_BACKEND,
        default_generation_max_output_tokens=2000,
        default_generation_temperature=0.0
        )
    app.eval_llm_client.set_generation_model(model_id = app_settings.EVAL_LLM_MODEL_ID)
    
    # vector db client
    app.vectordb_client = vectordb_provider_factory.create(
        provider_name=app_settings.VECTOR_DB_BACKEND,
        db_client=app.db_client
    )
    await app.vectordb_client.connect()


    app.template_parser = TemplateParser(language=app_settings.TEMPLATE_LANGUAGE, default_language=app_settings.TEMPLATE_DEFAULT_LANGUAGE)

    yield

    # ===== Shutdown Logic =====
    logger.info("Application is shutting down...")
    await app.storage_client.disconnect()
    await app.db_provider_factory.close()
    await app.vectordb_client.disconnect()
    if app.graph_client is not None:
        await app.graph_client.disconnect()


app = FastAPI(lifespan=lifespan)
setup_metrics(app)

app.include_router(welcome_router)
app.include_router(data_router)
app.include_router(rag_router)
app.include_router(eval_router)
app.include_router(triggers_router)

