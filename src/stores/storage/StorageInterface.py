from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager

from fastapi import UploadFile


class StorageInterface(ABC):

    @staticmethod
    def build_key(project_id: str, file_id: str) -> str:
        return f"{project_id}/{file_id}"

    @abstractmethod
    async def connect(self) -> None:
        """Prepare the backend (create folders / bucket)."""

    @abstractmethod
    async def upload(self, file: UploadFile, key: str,
                     chunk_size: int = 1024 * 1024) -> None:
        """Store the uploaded file under `key`. Raises on failure."""

    @abstractmethod
    async def save_bytes(self, key: str, data: bytes,
                        content_type: str | None = None) -> None:
        """Store raw bytes under `key`. Raises on failure."""

    @abstractmethod
    def local_path(self, key: str) -> AbstractAsyncContextManager:
        """Async context manager yielding a local file path for `key`."""

    @abstractmethod
    async def delete(self, key: str) -> None: ...

    @abstractmethod
    async def exists(self, key: str) -> bool: ...

    @abstractmethod
    async def disconnect(self) -> None: ...