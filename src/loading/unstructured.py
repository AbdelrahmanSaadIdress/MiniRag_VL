import base64, re
from io import StringIO
from pathlib import Path

import pandas as pd
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
from langchain_core.documents import Document

EXT = {"image/jpeg": "jpg", "image/png": "png"}
EMAIL = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')


class Unstructured:
    def __init__(self, file_path: str, project_id: str, file_id: str,
                summarizer=None, storage_client=None):
        self.file_path = file_path
        self.project_id = project_id
        self.file_id = file_id
        self.doc_name = Path(file_id).stem
        self.summarizer = summarizer
        self.storage_client = storage_client

        self.paper_title = None
        self.prepared = []
        self.images: list[dict] = []     # uploaded by the caller

    # ---------- helpers ----------
    def _image_key(self, image_id: str, ext: str) -> str:
        return self.storage_client.build_key(
            self.project_id, f"images/{self.doc_name}/{image_id}.{ext}"
        )

    def table_to_markdown(self, e):
        html_table = getattr(e.metadata, "text_as_html", None)
        if not html_table:
            return e.text
        try:
            return pd.read_html(StringIO(html_table))[0].to_markdown(index=False)
        except Exception:
            return html_table

    def _context_for(self, elements, idx):
        """Caption and nearest paragraph around an image."""
        page = elements[idx].metadata.page_number
        caption = ""
        for j in (idx + 1, idx - 1, idx + 2, idx - 2):
            if 0 <= j < len(elements):
                o = elements[j]
                if type(o).__name__ == "FigureCaption" and o.metadata.page_number == page:
                    caption = o.text.strip()
                    break
        context = ""
        for j in range(idx - 1, max(idx - 6, -1), -1):
            o = elements[j]
            if type(o).__name__ == "NarrativeText":
                context = o.text.strip()[:600]
                break
        
        return caption, context

    def _summarize(self, jobs):
        if self.summarizer:
            return self.summarizer.summarize_many(jobs)
        return [j["caption"] or "Figure" for j in jobs]      # no summarizer: caption only

    # ---------- main ----------
    def load(self):
        elements = partition_pdf(
            filename=self.file_path,
            infer_table_structure=True,
            strategy="hi_res",
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True,
        )

        first_title = next((e for e in elements if type(e).__name__ == "Title"), None)
        self.paper_title = first_title.text.strip() if first_title else self.doc_name

        # 1. collect image jobs with their context
        jobs, targets = [], []
        for idx, e in enumerate(elements):
            e.metadata.paper_title = self.paper_title
            if type(e).__name__ == "Image" and getattr(e.metadata, "image_base64", None):
                caption, context = self._context_for(elements, idx)
                jobs.append({"bytes": base64.b64decode(e.metadata.image_base64),
                            "title": self.paper_title,
                            "caption": caption, "context": context})
                targets.append((e, caption))
        # 2. summarize them all in one parallel batch
        summaries = self._summarize(jobs)

        # 3. attach id, key and summary to each image element
        counters = {}
        for (e, caption), job, summary in zip(targets, jobs, summaries):
            e.metadata.image_base64 = None                   # free memory
            if not summary or summary.strip().upper().startswith("SKIP"):
                continue                                     # no image_id, dropped below
            page = e.metadata.page_number
            counters[page] = counters.get(page, 0) + 1
            image_id = f"{self.doc_name}_p{page}_img{counters[page]}"
            mime = getattr(e.metadata, "image_mime_type", None) or "image/jpeg"
            key = self._image_key(image_id, EXT.get(mime, "jpg"))

            e.metadata.image_id = image_id
            e.metadata.image_key = key
            e.metadata.summary = summary
            e.metadata.caption = caption
            self.images.append({"image_id": image_id, "key": key, "page": page,
                                "content_type": mime, "summary": summary,
                                "bytes": job["bytes"]})

        # 4. clean and rewrite text
        self.prepared = []
        for e in elements:
            kind = type(e).__name__
            if kind in ("Header", "Footer", "FigureCaption", "ListItem"):
                continue
            if kind == "Text" and len((e.text or "").strip()) < 30:
                continue
            if e.text and len(e.text) < 200 and EMAIL.search(e.text):
                continue

            if kind == "Table":
                e.text = self.table_to_markdown(e)
            elif kind == "Image":
                if not getattr(e.metadata, "image_id", None):
                    continue
                cap = f" | {e.metadata.caption}" if e.metadata.caption else ""
                e.text = f"[IMAGE {e.metadata.image_id}{cap}]\n{e.metadata.summary}"
            self.prepared.append(e)

    def split(self):
        chunks = chunk_by_title(
            self.prepared, max_characters=10000,
            new_after_n_chars=6000, combine_text_under_n_chars=2000,
        )
        result = []
        for c in chunks:
            origs = c.metadata.orig_elements or []
            imgs = [o for o in origs if type(o).__name__ == "Image"
                    and getattr(o.metadata, "image_id", None)]
            result.append(Document(
                page_content=c.text,
                metadata={
                    "source": self.file_id,
                    "paper_title": self.paper_title,
                    "pages": sorted({o.metadata.page_number for o in origs
                                    if o.metadata.page_number}),
                    "image_ids": [o.metadata.image_id for o in imgs],
                    "image_keys": [o.metadata.image_key for o in imgs],
                    "has_table": any(type(o).__name__ == "Table" for o in origs),
                },
            ))
        return result