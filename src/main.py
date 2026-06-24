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

from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from stores.llm.templates import TemplateParser

from utils.metrices import setup_metrics

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ===== Startup Logic =====
    print("Application is starting...")
    app_settings = get_settings()
    # app.db_client = AsyncIOMotorClient(app_settings.MONGODB_URL)
    # app.db_ = app.db_client[app_settings.MONGODB_DATABASE]
    postgres_conn = f"postgresql+asyncpg://{app_settings.POSTGRES_USER}:{app_settings.POSTGRES_PASSWORD}@{app_settings.POSTGRES_HOST}:{app_settings.POSTGRES_PORT}/{app_settings.POSTGRES_DB}"
    app.db_engine = create_async_engine(postgres_conn)
    app.db_client = sessionmaker(app.db_engine,
                                class_=AsyncSession,
                                expire_on_commit=False)

    llm_provider_factory = LLMProviderFactory(app_settings)
    vectordb_provider_factory = VectorDBProviderFactory(app_settings)
    
    # generation client
    app.generation_client = llm_provider_factory.create(provider=app_settings.GENERATION_BACKEND)
    app.generation_client.set_generation_model(model_id = app_settings.GENERATION_MODEL_ID)

    # embedding client
    app.embedding_client = llm_provider_factory.create(provider=app_settings.EMBEDDING_BACKEND)
    app.embedding_client.set_embedding_model(model_id=app_settings.EMBEDDING_MODEL_ID,
                                            embedding_size=app_settings.EMBEDDING_MODEL_SIZE)
    
    # vector db client
    app.vectordb_client = vectordb_provider_factory.create(
        provider_name=app_settings.VECTOR_DB_BACKEND
    )
    app.vectordb_client.connect()

    app.template_parser = TemplateParser(language=app_settings.TEMPLATE_LANGUAGE, default_language=app_settings.TEMPLATE_DEFAULT_LANGUAGE)

    yield

    # ===== Shutdown Logic =====
    print("Application is shutting down...")
    # app.db_client.close()
    app.db_engine.dispose()
    app.vectordb_client.disconnect()


app = FastAPI(lifespan=lifespan)
setup_metrics(app)

app.include_router(welcome_router)
app.include_router(data_router)
app.include_router(rag_router)

