import os
import asyncio

from langchain_community.document_loaders import TextLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from models.enums import ProcessingEnum
from .BaseController import BaseController
from loading import Unstructured, VideoLoader



class ProcessController(BaseController):

    def __init__(self, project_id: str, storage_client):
        super().__init__()
        self.project_id = project_id
        self.storage_client = storage_client

    def get_file_extension(self, file_id: str):
        return os.path.splitext(file_id)[-1].lower()

    def get_file_loader(self, file_path: str, file_ext: str, file_id: str, project_id: str, pdf_handling_startegy: str, summarize_image):
        if file_ext == ProcessingEnum.TXT.value:
            return TextLoader(file_path, encoding="utf-8")
        if file_ext == ProcessingEnum.PDF.value:
            if pdf_handling_startegy == "Unstructured":
                return Unstructured(file_path, project_id, file_id, summarize_image, self.storage_client)
            return PyMuPDFLoader(file_path)
        if file_ext == ProcessingEnum.VID.value:
            return VideoLoader(file_path)
        if file_ext == ProcessingEnum.MD.value:
            return TextLoader(file_path, encoding="utf-8")
        return None

    async def get_file_content(self, file_id: str, project_id: str,
                        pdf_handling_startegy: str = None, summarize_image=None):
        file_ext = self.get_file_extension(file_id)
        key = self.storage_client.build_key(self.project_id, file_id)

        async with self.storage_client.local_path(key) as file_path:
            loader = self.get_file_loader(file_path, file_ext, file_id, project_id,
                                        pdf_handling_startegy, summarize_image)
            if loader is None:
                return None

            if isinstance(loader, Unstructured):
                def run():
                    loader.load()
                    return loader.split()          # list[Document], already chunked
                docs = await asyncio.to_thread(run)

                # upload images (async provider), after the sync work
                for img in loader.images:
                    await self.storage_client.save_bytes(
                        img["key"], img["bytes"], img["content_type"])
                loader.images.clear()
                self.already_chunked = True
                return docs                        # keep metadata as built in split()

            docs = await asyncio.to_thread(loader.load)

        for doc in docs:
            doc.metadata["source"] = file_id
            doc.metadata.pop("file_path", None)
        self.already_chunked = False
        return docs

    def process_file_content(self, file_content: list, chunker):
        return chunker.split(file_content)