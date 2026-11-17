from .VectorDBEnums import VectorDBEnums
from .providers import QdrantDBProvider, PgVectorProvider
from controllers.BaseController import BaseController
from motor.motor_asyncio import AsyncIOMotorDatabase
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

class VectorDBProviderFactory:
    def __init__(self, config: dict):
        self.config = config
        self.base_controller = BaseController()

    def create(self, provider_name: str, db_client : object=None):
        db_path = self.base_controller.get_database_path(db_name=self.config.VECTOR_DB_PATH)
        if provider_name == VectorDBEnums.QDRANT.value:
            return QdrantDBProvider(
                db_path=db_path,
                distance_method=self.config.VECTOR_DB_DISTANCE_METHOD,
                url=self.config.VECTOR_DB_URL or None,
                api_key=self.config.VECTOR_DB_API_KEY or None,
            )
        elif provider_name == VectorDBEnums.PGVECTOR.value:
            if isinstance(db_client, AsyncIOMotorDatabase):
                postgres_conn = f"postgresql+asyncpg://{self.config.POSTGRES_USER}:{self.config.POSTGRES_PASSWORD}@{self.config.POSTGRES_HOST}:{self.config.POSTGRES_PORT}/{self.config.POSTGRES_DB}"
                db_engine = create_async_engine(postgres_conn)
                db_client = sessionmaker(
                    db_engine,
                    class_=AsyncSession,
                    expire_on_commit=False
                    )

            return PgVectorProvider(
                db_client = db_client,
                default_vector_size = self.config.EMBEDDING_MODEL_SIZE,
                distance_method = self.config.VECTOR_DB_DISTANCE_METHOD,
                index_method= self.config.VECTOR_DB_INDEX_METHOD,
                index_threshold = self.config.VECTOR_DB_PGVEC_INDEX_THRESHOLD
            )
    
        else:
            raise ValueError(f"Unsupported vector database provider: {provider_name}")