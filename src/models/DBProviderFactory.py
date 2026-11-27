from .DBEnums import DBEnums

import logging
logger = logging.getLogger("uvicorn.error")

from motor.motor_asyncio import AsyncIOMotorClient
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker


class DBProviderFactory:

    def __init__(self, config: dict):
        self.config = config
        self.mongo_connection = None
        self.db_engine = None

    def create_chat_models(self, provider: str):
        if provider == DBEnums.POSTGRESQL.value:
            from .providers.postgresql import PostgresqlChatSessionModel, PostgresqlChatQuestionModel
            from .providers.postgresql.schemas import ChatSession, ChatQuestion
            return PostgresqlChatSessionModel, PostgresqlChatQuestionModel, ChatSession, ChatQuestion
        if provider == DBEnums.MONGODB.value:
            from .providers.mongo import MongoChatSessionModel, MongoChatQuestionModel
            from .providers.mongo.schemas import ChatSession, ChatQuestion
            return MongoChatSessionModel, MongoChatQuestionModel, ChatSession, ChatQuestion
        return None, None, None, None

    def create_eval_models(self, provider: str):
        if provider == DBEnums.POSTGRESQL.value:
            from .providers.postgresql import PostgresqlEvalRunModel
            from .providers.postgresql.schemas import EvalRun
            return PostgresqlEvalRunModel, EvalRun
        if provider == DBEnums.MONGODB.value:
            from .providers.mongo import MongoEvalRunModel
            from .providers.mongo.schemas import EvalRun
            return MongoEvalRunModel, EvalRun
        return None, None

    def create(self, provider: str):
        if provider == DBEnums.POSTGRESQL.value:
            logger.info("Creating PostgreSQL provider")
            postgres_conn = f"postgresql+asyncpg://{self.config.POSTGRES_USER}:{self.config.POSTGRES_PASSWORD}@{self.config.POSTGRES_HOST}:{self.config.POSTGRES_PORT}/{self.config.POSTGRES_DB}"
            self.db_engine = create_async_engine(postgres_conn)
            self.db_client = sessionmaker(
                self.db_engine,
                class_=AsyncSession,
                expire_on_commit=False
                )
            
            from .providers.postgresql import PostgresqlAssetModel, PostgresqlDataChunkModel, PostgresqlProjectModel, PostgresqlBaseDataModel
            from .providers.postgresql.schemas import Asset, DataChunk, Project
            return self.db_client, PostgresqlProjectModel, PostgresqlDataChunkModel, PostgresqlAssetModel, Project, DataChunk, Asset
        
        elif provider == DBEnums.MONGODB.value:
            logger.info("Creating MongoDB provider")
            self.mongo_connection = AsyncIOMotorClient(self.config.MONGODB_URL)
            self.db_client = self.mongo_connection[self.config.MONGODB_DATABASE]

            from .providers.mongo import MongoProjectModel, MongoDataChunkModel, MongoAssetModel
            from .providers.mongo.schemas import Project, DataChunk, Asset
            return self.db_client, MongoProjectModel, MongoDataChunkModel, MongoAssetModel, Project, DataChunk, Asset

        logger.error(f"Unsupported database provider: {provider}")
        return None

    async def close(self):
        if self.mongo_connection:
            await self.mongo_connection.close()
            logger.info("MongoDB connection closed.")
        elif self.db_engine:
            await self.db_engine.dispose()
            logger.info("PostgreSQL engine disposed.")
