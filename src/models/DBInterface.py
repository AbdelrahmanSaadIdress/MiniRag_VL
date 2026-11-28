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

    async def set_project_description(self, project_id: str, description: str):
        return None

    async def set_project_language(self, project_id: str, language):
        return None

    async def bump_index_version(self, project_id: str):
        return None

    async def get_other_projects(self, exclude_project_id: str, limit: int = 10):
        return []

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

    async def get_chunks_by_ids(self, project_id: str, chunk_ids: list):
        return []
    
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


class SessionModelInterface(BaseDataModelInterface):
    @abstractmethod
    async def create_session(self, project_id: str): ...

    @abstractmethod
    async def get_session_by_uuid(self, session_uuid: str): ...

    @abstractmethod
    async def get_session_by_id(self, session_id: int): ...

    @abstractmethod
    async def update_summary(self, session_id: int, expected_version: int,
                            summary: str, summarized_until_question_id: int) -> bool: ...


class QuestionModelInterface(BaseDataModelInterface):
    @abstractmethod
    async def create_question(self, question, embedding=None): ...

    @abstractmethod
    async def get_unsummarized_questions(self, session_id: int, after_id: int = 0, limit=None): ...

    @abstractmethod
    async def find_cached_answer(self, project_id: str, index_version: int,
                                vector: list, min_score: float): ...