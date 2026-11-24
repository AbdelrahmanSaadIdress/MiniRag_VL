import hashlib, io, time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image


def prepare_image(raw: bytes, max_side: int = 1568, min_side: int = 80):
    """Downscale to JPEG. Returns None for unreadable or tiny images."""
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None
    if min(im.size) < min_side:
        return None
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


class ImageSummarizer:
    def __init__(self, call_fn, prompt_fn, workers: int = 4, retries: int = 3):
        self.call_fn = call_fn        # (jpeg_bytes, prompt) -> str | None
        self.prompt_fn = prompt_fn    # (title, caption, context) -> str
        self.workers = workers
        self.retries = retries
        self.cache = {}               # sha256 -> summary

    def _one(self, job):
        jpeg = prepare_image(job["bytes"])
        if jpeg is None:
            return "SKIP"
        h = hashlib.sha256(jpeg).hexdigest()
        if h in self.cache:
            return self.cache[h]

        prompt = self.prompt_fn(job["title"], job["caption"] or "(none)",
                                job["context"] or "(none)")
        for attempt in range(self.retries):
            try:
                out = self.call_fn(jpeg, prompt)
                if not out:
                    raise RuntimeError("empty response")
                self.cache[h] = out
                return out
            except Exception:
                time.sleep(2 ** attempt)
        return job["caption"] or "Figure (summary unavailable)"

    def summarize_many(self, jobs):
        # with ThreadPoolExecutor(self.workers) as ex:
        #     return list(ex.map(self._one, jobs))
        return [ self._one(job) for job in jobs]