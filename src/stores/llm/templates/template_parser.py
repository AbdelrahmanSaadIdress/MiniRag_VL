import importlib
import os
from typing import Optional

from utils.language import detect_language


class TemplateParser:
    """Stateless per request: the language is passed in, never stored per call."""

    def __init__(self, language: str = None, default_language: str = "en"):
        self.current_path = os.path.dirname(os.path.abspath(__file__))
        self.default_language = default_language
        self.auto = (language or "").strip().lower() == "auto"
        self.language = default_language if self.auto else (self._valid(language) or default_language)

    def _locales_dir(self) -> str:
        return os.path.join(self.current_path, "locales")

    def _valid(self, language: Optional[str]) -> Optional[str]:
        if not language:
            return None
        code = language.strip().lower().split("-")[0]        # "ar-EG" -> "ar"
        return code if os.path.isdir(os.path.join(self._locales_dir(), code)) else None

    def available_languages(self) -> list:
        return sorted(d for d in os.listdir(self._locales_dir())
                    if os.path.isdir(os.path.join(self._locales_dir(), d)) and not d.startswith("__"))

    def resolve(self, requested: str = None, text: str = None, project_language: str = None) -> str:
        """request > project > auto-detect > .env default"""
        for candidate in (requested, project_language):
            valid = self._valid(candidate)
            if valid:
                return valid
        if self.auto and text:
            detected = self._valid(detect_language(text, self.default_language))
            if detected:
                return detected
        return self.language

    def get(self, group: str, key: str, vars: dict = None, language: str = None):
        if not group or not key:
            return None
        vars = vars or {}

        tried = []
        for lang in (self._valid(language), self.language, self.default_language):
            if not lang or lang in tried:
                continue
            tried.append(lang)
            if not os.path.exists(os.path.join(self._locales_dir(), lang, f"{group}.py")):
                continue
            module = importlib.import_module(f"stores.llm.templates.locales.{lang}.{group}")
            template = getattr(module, key, None)
            if template is not None:
                return template.substitute(vars)
        return None