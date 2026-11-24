import os
import asyncio
import logging
import tempfile
from contextlib import asynccontextmanager

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError
from fastapi import UploadFile

from ..StorageInterface import StorageInterface


class S3StorageProvider(StorageInterface):
    """Works with MinIO, AWS S3, and other S3-compatible servers."""

    def __init__(self, endpoint_url: str, access_key: str, secret_key: str,
                bucket: str, region: str = "us-east-1"):
        self.bucket = bucket
        self.logger = logging.getLogger("uvicorn")

        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint_url or None,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},   # required for MinIO
            ),
        )

    async def connect(self) -> None:
        def _ensure_bucket():
            try:
                self.client.head_bucket(Bucket=self.bucket)
            except ClientError as e:
                code = e.response["Error"]["Code"]
                if code in ("404", "NoSuchBucket", "NotFound"):
                    self.client.create_bucket(Bucket=self.bucket)
                    self.logger.info("Created bucket: %s", self.bucket)
                else:
                    raise

        await asyncio.to_thread(_ensure_bucket)
        self.logger.info("Connected to S3 storage, bucket: %s", self.bucket)

    async def upload(self, file: UploadFile, key: str,
                     chunk_size: int = 1024 * 1024) -> None:
        # boto3 is synchronous, so run it in a worker thread.
        # upload_fileobj handles multipart uploads for large files itself.
        extra_args = {"ContentType": file.content_type} if file.content_type else None
        await asyncio.to_thread(
            self.client.upload_fileobj,
            file.file, self.bucket, key,
            ExtraArgs=extra_args,
        )
        self.logger.info("Uploaded to s3://%s/%s", self.bucket, key)

    async def save_bytes(self, key: str, data: bytes,
                     content_type: str | None = None) -> None:
        kwargs = {"ContentType": content_type} if content_type else {}
        await asyncio.to_thread(
            self.client.put_object, Bucket=self.bucket, Key=key, Body=data, **kwargs
        )

    @asynccontextmanager
    async def local_path(self, key: str):
        suffix = os.path.splitext(key)[-1]       # loaders rely on the extension
        fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        try:
            await asyncio.to_thread(
                self.client.download_file, self.bucket, key, tmp_path
            )
            yield tmp_path
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(
            self.client.delete_object, Bucket=self.bucket, Key=key
        )

    async def exists(self, key: str) -> bool:
        try:
            await asyncio.to_thread(
                self.client.head_object, Bucket=self.bucket, Key=key
            )
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise
    
    async def disconnect(self) -> None:
        await asyncio.to_thread(self.client.close)
        self.logger.info("Disconnected from S3 storage")