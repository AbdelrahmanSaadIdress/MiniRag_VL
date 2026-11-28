import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional

from json_repair import repair_json

logger = logging.getLogger("uvicorn")

MAX_ENTITIES = 30
MAX_RELATIONS = 40
MAX_NAME_CHARS = 80


def normalize(name: Optional[str]) -> str:
    """Same function is used at write time and in the graph query,
    so 'GPT-4' and 'gpt-4 ' end up as one node."""
    return " ".join(str(name or "").lower().split())


class GraphExtractor:
    """One LLM call per chunk -> {"entities": [...], "relations": [...]}."""

    def __init__(self, generate_fn: Callable[[str], Optional[str]], template_parser,
                max_chars: int = 3000, language: str = "en"):
        self.generate_fn = generate_fn
        self.template_parser = template_parser
        self.max_chars = max_chars
        self.language = language

    def _empty(self) -> dict:
        return {"entities": [], "relations": []}

    def extract(self, text: str) -> dict:
        passage = (text or "").strip()[: self.max_chars]
        if not passage:
            return self._empty()

        prompt = self.template_parser.get(
            "graph", "extraction_prompt", {"passage": passage}, language=self.language
        )
        try:
            raw = self.generate_fn(prompt)
        except Exception:
            logger.exception("Graph extraction call failed")
            return self._empty()
        return self._parse(raw)

    def extract_many(self, texts: List[str], workers: int = 4) -> List[dict]:
        """Order of the results matches the order of `texts`."""
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            return list(pool.map(self.extract, texts))

    # ───────────────────────────── parsing ─────────────────────────────

    def _parse(self, raw: Optional[str]) -> dict:
        if not raw:
            return self._empty()
        try:
            data = repair_json(raw, return_objects=True)
        except Exception:
            return self._empty()
        if isinstance(data, list):
            data = next((d for d in data if isinstance(d, dict)), None)
        if not isinstance(data, dict):
            return self._empty()

        entities = {}
        for item in data.get("entities") or []:
            if not isinstance(item, dict):
                continue
            name = normalize(item.get("name"))
            if 2 <= len(name) <= MAX_NAME_CHARS and name not in entities:
                entities[name] = {"name": name, "type": str(item.get("type") or "Other").strip()}
            if len(entities) >= MAX_ENTITIES:
                break

        relations, seen = [], set()
        for item in data.get("relations") or []:
            if not isinstance(item, dict):
                continue
            source, target = normalize(item.get("source")), normalize(item.get("target"))
            rel_type = normalize(item.get("type")) or "related"
            # keep only relations between extracted entities, no self-loops
            if source not in entities or target not in entities or source == target:
                continue
            key = (source, target, rel_type)
            if key in seen:
                continue
            seen.add(key)
            relations.append({"source": source, "target": target, "type": rel_type})
            if len(relations) >= MAX_RELATIONS:
                break

        return {"entities": list(entities.values()), "relations": relations}