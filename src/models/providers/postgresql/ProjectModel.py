import select

from .BaseDataModel import PostgresqlBaseDataModel
from .schemas.project import Project
from .BaseDataModel import PostgresqlBaseDataModel
from sqlalchemy.future import select
from sqlalchemy import func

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