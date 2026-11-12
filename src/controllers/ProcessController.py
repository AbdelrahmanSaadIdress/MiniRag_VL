import os
import asyncio

from langchain_community.document_loaders import TextLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from models.enums import ProcessingEnum
from .BaseController import BaseController


class ProcessController(BaseController):

    def __init__(self, project_id: str, storage_client):
        super().__init__()
        self.project_id = project_id
        self.storage_client = storage_client

    def get_file_extension(self, file_id: str):
        return os.path.splitext(file_id)[-1].lower()

    def get_file_loader(self, file_path: str, file_ext: str):
        if file_ext == ProcessingEnum.TXT.value:
            return TextLoader(file_path, encoding="utf-8")
        if file_ext == ProcessingEnum.PDF.value:
            return PyMuPDFLoader(file_path)
        if file_ext == ProcessingEnum.MD.value:
            return TextLoader(file_path, encoding="utf-8")
        return None

    async def get_file_content(self, file_id: str):
        file_ext = self.get_file_extension(file_id)
        key = self.storage_client.build_key(self.project_id, file_id)

        # local backend yields the real path; S3 downloads to a temp file
        async with self.storage_client.local_path(key) as file_path:
            loader = self.get_file_loader(file_path, file_ext)
            if loader is None:
                return None

            # loaders are synchronous, so keep them off the event loop
            docs = await asyncio.to_thread(loader.load)

        # replace temp/local paths with something stable for citations
        for doc in docs:
            doc.metadata["source"] = file_id
            doc.metadata.pop("file_path", None)

        return docs

    # def process_file_content(self, file_content: list, file_id: str,
    #                          chunk_size: int = 100, overlap_size: int = 20):
    #     text_splitter = RecursiveCharacterTextSplitter(
    #         chunk_size=chunk_size,
    #         chunk_overlap=overlap_size,
    #         length_function=len,
    #     )
    #     texts = [rec.page_content for rec in file_content]
    #     metadatas = [rec.metadata for rec in file_content]
    #     return text_splitter.create_documents(texts, metadatas=metadatas)
    def process_file_content(self, file_content: list, chunker):
        return chunker.split(file_content)