import select

from .BaseDataModel import PostgresqlBaseDataModel
from .schemas.project import Project
from .BaseDataModel import PostgresqlBaseDataModel
from sqlalchemy.future import select
from sqlalchemy import func, update

from models.DBInterface import ProjectModelInterface

class PostgresqlProjectModel(ProjectModelInterface, PostgresqlBaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client)
        
    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        return instance

    async def create_project(self, project: Project) -> Project:
        """Insert a new project and return it with its generated _id."""
        async with self.db_client() as session:
            async with session.begin():
                session.add(project)
            await session.commit()
            await session.refresh(project)
        return project

    async def set_project_language(self, project_id: str, language: str | None) -> Project | None:
        async with self.db_client() as session:
            async with session.begin():
                result = await session.execute(
                    select(Project).where(Project.project_id == project_id)
                )
                project = result.scalar_one_or_none()
                if project is None:
                    return None
                project.project_language = (language or "").strip().lower() or None
        return project

    async def get_project(self, project_id: str) -> Project | None:
        """Return the project with the given project_id, or None."""
        async with self.db_client() as session:
            async with session.begin():
                query = select(Project).where(Project.project_id == project_id)
                result = await session.execute(query)
                project = result.scalar_one_or_none()
        return project

    async def get_project_or_create_one(self, project_id: str) -> Project:
        """Return the existing project, or create it if it doesn't exist."""
        async with self.db_client() as session:
            async with session.begin():
                query = select(Project).where(Project.project_id == project_id)
                result = await session.execute(query)
                project = result.scalar_one_or_none()
                if project is None:
                    project_rec = Project(
                        project_id = project_id
                    )

                    project = await self.create_project(project=project_rec)
                    return project
                else:
                    return project

    async def get_all_projects(self, page: int = 1, page_size: int = 10):
        """Return (projects, total_pages) using simple pagination."""
        async with self.db_client() as session:
            async with session.begin():
                total_projects_query = select(func.count(Project.project_id))
                total_projects_result = await session.execute(total_projects_query)
                total_projects = total_projects_result.scalar_one()

                total_pages = (total_projects + page_size - 1) // page_size

                offset = (page - 1) * page_size
                projects_query = select(Project).offset(offset).limit(page_size)
                projects_result = await session.execute(projects_query)
                projects = projects_result.scalars().all()
        return projects, total_pages
    
    async def delete_project(self, project_id: str) -> bool:
        """Delete a project. Returns True if something was deleted."""
        async with self.db_client() as session:
            async with session.begin():
                query = select(Project).where(Project.project_id == project_id)
                result = await session.execute(query)
                project = result.scalar_one_or_none()
                if project is None:
                    return False
                await session.delete(project)
            await session.commit()
        return True

    async def set_project_description(self, project_id: str, description: str) -> Project | None:
        async with self.db_client() as session:
            async with session.begin():
                result = await session.execute(
                    select(Project).where(Project.project_id == project_id)
                )
                project = result.scalar_one_or_none()
                if project is None:
                    return None
                project.project_description = (description or "").strip() or None
        return project

    async def bump_index_version(self, project_id: str) -> int | None:
        """Invalidates the semantic cache of the project."""
        async with self.db_client() as session:
            async with session.begin():
                result = await session.execute(
                    update(Project)
                    .where(Project.project_id == project_id)
                    .values(index_version=Project.index_version + 1)
                    .returning(Project.index_version)
                )
                return result.scalar_one_or_none()

    async def get_other_projects(self, exclude_project_id: str, limit: int = 10):
        """Other projects that have a description (what the router can redirect to)."""
        async with self.db_client() as session:
            result = await session.execute(
                select(Project)
                .where(
                    Project.project_id != exclude_project_id,
                    Project.project_description.is_not(None),
                    Project.project_description != "",
                )
                .order_by(Project.project_id)
                .limit(limit)
            )
            return result.scalars().all()