import asyncio
import json
import logging
from dataclasses import dataclass
from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional, Literal

from .BaseController import BaseController
from models.enums import RouteEnum

from json_repair import repair_json


logger = logging.getLogger("uvicorn")


@dataclass
class RouteDecision:
    standalone_question: str
    route: RouteEnum = RouteEnum.IN_SCOPE
    confidence: Optional[float] = None       # None = the router did not run
    suggested_project_id: Optional[str] = None
    user_message: Optional[str] = None


def _extract_json(raw: Optional[str]) -> Optional[dict]:
    """Tolerates code fences and text around the JSON object."""
    if not raw:
        return None
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None

class RouterOutput(BaseModel):
    standalone_question: str = Field(
        description="The user's message rewritten as a self-contained question, same language."
    )
    route: Literal["in_scope", "other_project", "out_of_scope"]
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the route, between 0 and 1.")
    suggested_project_id: Optional[str] = Field(
        default=None, description="Id from the list of other knowledge bases, or null."
    )
    user_message: Optional[str] = Field(
        default=None, description="Message for the user. Null when route is in_scope."
    )

def parse_router_output(raw: Optional[str]) -> Optional[RouterOutput]:
    if not raw:
        return None
    try:
        data = repair_json(raw, return_objects=True)
    except Exception:
        logger.exception("json_repair failed")
        return None
    # repair_json can return a list if the model wrapped the object in one
    if isinstance(data, list):
        data = next((d for d in data if isinstance(d, dict)), None)
    if not isinstance(data, dict):
        return None

    try:
        return RouterOutput.model_validate(data)
    except ValidationError as e:
        logger.warning("Router output failed validation: %s", e)
        return None


class RouterController(BaseController):
    """One LLM call: rewrite the question as standalone + decide the route.
    Every failure path fails OPEN (in_scope): retrieval and its score
    threshold remain the second safety net."""

    def __init__(self, generation_client, template_parser):
        super().__init__()
        self.generation_client = generation_client
        self.template_parser = template_parser

    async def decide(self, project, question: str, summary: Optional[str],
                    recent_turns_text: str, other_projects: list, language: Optional[str] = None) -> RouteDecision:
        passthrough = RouteDecision(standalone_question=question)

        if not self.app_settings.ROUTER_ENABLED:
            return passthrough

        description = " ".join((project.project_description or "").split())
        has_history = bool(summary or recent_turns_text)
        if not description and not has_history:
            return passthrough                      # nothing to rewrite, nothing to judge

        valid_ids = {p.project_id for p in other_projects}
        others_text = "\n".join(
            f"- id: {p.project_id}\n  covers: {' '.join((p.project_description or '').split())}"
            for p in other_projects
        ) or "(none)"

        system_prompt = self.template_parser.get("chat", "router_system_prompt", {}, language=language)

        user_prompt = self.template_parser.get("chat", "router_user_prompt", {
            "current_description": description or "(no description available)",
            "other_projects": others_text,
            "summary": summary or "(none)",
            "recent_turns": recent_turns_text or "(none)",
            "question": question,
        }, language=language)
        try:
            raw = await asyncio.to_thread(
                self.generation_client.generate_text,
                message=user_prompt,
                chat_history=[self.generation_client.construct_prompt(
                    message=system_prompt,
                    role=self.generation_client.enums.SYSTEM.value,
                )],
                max_output_tokens=500,
                temperature=0.0,
            )

        except Exception:
            logger.exception("Router call failed, failing open")
            return passthrough

        out = parse_router_output(raw)
        if out is None:
            logger.warning("Router returned unparsable output, failing open. raw=%r", raw)
            return passthrough
        return self._validate(out, question, bool(description), valid_ids)

    def _validate(self, out: RouterOutput, question: str, has_description: bool, valid_ids: set) -> RouteDecision:
        standalone = out.standalone_question.strip() or question
        route = RouteEnum(out.route)
        suggested = out.suggested_project_id if out.suggested_project_id in valid_ids else None
        message = (out.user_message or "").strip() or None

        if not has_description or route == RouteEnum.IN_SCOPE:
            return RouteDecision(standalone_question=standalone, confidence=out.confidence, route=route)

        if (out.confidence < self.app_settings.ROUTER_CONFIDENCE_THRESHOLD
                or not message
                or (route == RouteEnum.OTHER_PROJECT and suggested is None)):
            
            return RouteDecision(standalone_question=standalone, confidence=out.confidence, route=route)
        return RouteDecision(
            standalone_question=standalone,
            route=route,
            confidence=out.confidence,
            suggested_project_id=suggested if route == RouteEnum.OTHER_PROJECT else None,
            user_message=message,
        )