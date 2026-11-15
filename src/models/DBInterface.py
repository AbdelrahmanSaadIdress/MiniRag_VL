from abc import ABC, abstractmethod


class BaseDataModelInterface(ABC):
    @classmethod
    @abstractmethod
    async def create_instance(cls, connection): ...


class ProjectModelInterface(BaseDataModelInterface):
    @abstractmethod
    async def create_project(self, project): ...

    @abstractmethod
    async def get_project(self, project_id: str): ...

    @abstractmethod
    async def get_project_or_create_one(self, project_id: str): ...

    @abstractmethod
    async def get_all_projects(self, page: int = 1, page_size: int = 10): ...

    @abstractmethod
    async def delete_project(self, project_id: str) -> bool: ...


class AssetModelInterface(BaseDataModelInterface):
    @abstractmethod
    async def create_asset(self, asset): ...

    @abstractmethod
    async def get_asset(self, asset_id: str): ...

    @abstractmethod
    async def get_asset_or_create_one(self, asset_id: str): ...

    @abstractmethod
    async def get_all_assets(self, page: int = 1, page_size: int = 10): ...

    @abstractmethod
    async def delete_asset(self, asset_id: str) -> bool: ...

    @abstractmethod
    async def get_all_project_assets(self, asset_project_id: str, asset_type: str): ...

    @abstractmethod
    async def get_asset_record_by_id_and_name(self, asset_project_id: str, asset_name: str): ...


class DataChunkModelInterface(BaseDataModelInterface):
    @abstractmethod
    async def create_data_chunk(self, data_chunk): ...

    @abstractmethod
    async def get_chunk(self, data_chunk_id: str): ...

    @abstractmethod
    async def get_chunk_or_create_one(self, data_chunk_id: str): ...

    @abstractmethod
    async def get_all_chunks(self, page: int = 1, page_size: int = 10): ...

    @abstractmethod
    async def delete_chunk(self, data_chunk_id: str) -> bool: ...

    @abstractmethod
    async def insert_many_chunks(self, chunks, batch_size: int = 100): ...

    @abstractmethod
    async def delete_chunks_by_project_id(self, project_id: str): ...

    @abstractmethod
    async def delete_chunks_by_asset_id(self, asset_id): ...


    @abstractmethod
    async def get_project_chunks(self, project_id: str, page_no: int = 1, page_size: int = 50): ...

    @abstractmethod
    async def get_asset_chunks(self, asset_id: str, page_no: int = 1, page_size: int = 50): ...

    @abstractmethod
    async def get_chunks_by_node_ids(self, project_id: str, node_ids: list): ...