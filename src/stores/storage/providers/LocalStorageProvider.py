import os
import asyncio
import logging
from contextlib import asynccontextmanager

import aiofiles
from fastapi import UploadFile

from ..StorageInterface import StorageInterface


class LocalStorageProvider(StorageInterface):

    def __init__(self, base_dir: str):
        self.base_dir = os.path.abspath(base_dir)
        self.logger = logging.getLogger("uvicorn")

    def _resolve(self, key: str) -> str:
        path = os.path.abspath(os.path.join(self.base_dir, key))
        # block path traversal such as "../../etc/passwd"
        if os.path.commonpath([self.base_dir, path]) != self.base_dir:
            raise ValueError(f"Invalid storage key: {key}")
        return path

    async def connect(self) -> None:
        os.makedirs(self.base_dir, exist_ok=True)
        self.logger.info("Local storage ready at: %s", self.base_dir)

    async def upload(self, file: UploadFile, key: str,
                     chunk_size: int = 1024 * 1024) -> None:
        path = self._resolve(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)

        self.logger.info("Writing file to local disk: %s", path)
        async with aiofiles.open(path, "wb") as f:
            while chunk := await file.read(chunk_size):
                await f.write(chunk)
        self.logger.info("Finished writing file: %s", path)

    async def save_bytes(self, key: str, data: bytes,
                     content_type: str | None = None) -> None:
        path = self._resolve(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        async with aiofiles.open(path, "wb") as f:
            await f.write(data)

    @asynccontextmanager
    async def local_path(self, key: str):
        path = self._resolve(key)
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found in local storage: {key}")
        yield path          # nothing to clean up, it's the real file

    async def delete(self, key: str) -> None:
        path = self._resolve(key)
        if os.path.exists(path):
            await asyncio.to_thread(os.remove, path)

    async def exists(self, key: str) -> bool:
        return os.path.exists(self._resolve(key))

    async def disconnect(self) -> None:
        self.logger.info("Disconnected from local storage")