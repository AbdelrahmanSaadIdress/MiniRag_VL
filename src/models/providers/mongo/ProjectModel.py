from .BaseDataModel import MongoBaseDataModel
from .schemas.project import Project
from models.enums.DataBaseEnum import DataBaseEnum
from pymongo import ReturnDocument

from models.DBInterface import ProjectModelInterface

class MongoProjectModel(ProjectModelInterface, MongoBaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client)
        self.collection = self.db_client[DataBaseEnum.COLLECTION_PROJECT_NAME.value]
        self.schema = Project

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        all_collections = await self.db_client.list_collection_names()
        if DataBaseEnum.COLLECTION_PROJECT_NAME.value not in all_collections:
            indexes = Project.get_indexes()
            for index in indexes:
                await self.collection.create_index(
                    index["key"],
                    name=index["name"],
                    unique=index["unique"],
                )

    async def create_project(self, project: Project) -> Project:
        """Insert a new project and return it with its generated _id."""
        result = await self.collection.insert_one(
            project.model_dump(by_alias=True, exclude={"id"})
        )
        project.id = result.inserted_id
        return project

    async def set_project_description(self, project_id: str, description: str):
        await self.collection.update_one(
            {"project_id": project_id},
            {"$set": {"project_description": (description or "").strip() or None}})
        return await self.get_project(project_id)

    async def set_project_language(self, project_id: str, language):
        await self.collection.update_one(
            {"project_id": project_id},
            {"$set": {"project_language": (language or "").strip().lower() or None}})
        return await self.get_project(project_id)

    async def bump_index_version(self, project_id: str):
        """Invalidates the semantic cache. The pipeline update also handles
        old documents that have no index_version field yet."""
        doc = await self.collection.find_one_and_update(
            {"project_id": project_id},
            [{"$set": {"index_version": {"$add": [{"$ifNull": ["$index_version", 1]}, 1]}}}],
            return_document=ReturnDocument.AFTER,
        )
        return doc["index_version"] if doc else None

    async def get_other_projects(self, exclude_project_id: str, limit: int = 10):
        cursor = (self.collection.find({
            "project_id": {"$ne": exclude_project_id},
            "project_description": {"$nin": [None, ""]},
        }).sort("project_id", 1).limit(limit))
        return [Project(**d) async for d in cursor]

    async def get_project(self, project_id: str) -> Project | None:
        """Return the project with the given project_id, or None."""
        record = await self.collection.find_one({"project_id": project_id})
        if record is None:
            return None
        return Project(**record)

    async def get_project_or_create_one(self, project_id: str) -> Project:
        """Return the existing project, or create it if it doesn't exist."""
        project = await self.get_project(project_id)
        if project is None:
            project = await self.create_project(Project(project_id=project_id))
        return project

    async def get_all_projects(self, page: int = 1, page_size: int = 10):
        """Return (projects, total_pages) using simple pagination."""
        total_documents = await self.collection.count_documents({})
        total_pages = total_documents // page_size
        if total_documents % page_size > 0:
            total_pages += 1

        cursor = (
            self.collection.find()
            .skip((page - 1) * page_size)
            .limit(page_size)
        )
        projects = [Project(**document) async for document in cursor]
        return projects, total_pages

    async def delete_project(self, project_id: str) -> bool:
        """Delete a project. Returns True if something was deleted."""
        result = await self.collection.delete_one({"project_id": project_id})
        return result.deleted_count > 0