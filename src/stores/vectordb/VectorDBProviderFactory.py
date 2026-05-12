from .VectorDBEnums import VectorDBEnums
from .providers import QdrantDBProvider
from controllers.BaseController import BaseController


class VectorDBProviderFactory:
    def __init__(self, config: dict):
        self.config = config
        self.base_controller = BaseController()

    def create(self, provider_name: str):
        db_path = self.base_controller.get_database_path(db_name=self.config.VECTOR_DB_PATH)
        
        if provider_name == VectorDBEnums.QDRANT.value:
            return QdrantDBProvider(
                        db_path=db_path,
                        distance_method=self.config.VECTOR_DB_DISTANCE_METHOD
                    )
    
        else:
            raise ValueError(f"Unsupported vector database provider: {provider_name}")