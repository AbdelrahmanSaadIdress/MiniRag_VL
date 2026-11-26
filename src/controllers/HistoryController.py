import asyncio
import logging
from dataclasses import dataclass
from typing import List, Optional

from .BaseController import BaseController

logger = logging.getLogger("uvicorn")


@dataclass
class HistoryContext:
    session: object
    summary: Optional[str]
    turns: list          # ChatQuestion rows not yet in the summary, oldest first


class HistoryController(BaseController):
    """History = summary of old turns + every turn not yet summarized.
    Using "not yet summarized" (instead of a fixed window) means a slow
    background summarizer never causes a turn to disappear from the context."""

    def __init__(self, session_model, question_model, generation_client, template_parser):
        super().__init__()
        self.session_model = session_model
        self.question_model = question_model
        self.generation_client = generation_client
        self.template_parser = template_parser

    async def load(self, session) -> HistoryContext:
        cap = max(self.app_settings.HISTORY_RECENT_TURNS * 3, 6)    # safety cap if summarizing lags
        turns = await self.question_model.get_unsummarized_questions(
            session_id=session.id,
            after_id=session.summarized_until_question_id,
            limit=cap,
        )
        return HistoryContext(session=session, summary=session.summary, turns=turns)

    @staticmethod
    def format_turns(turns: list, max_answer_chars: int = 500) -> str:
        lines = []
        for t in turns:
            lines.append(f"User: {t.question_text}")
            if t.response_text:
                lines.append(f"Assistant: {t.response_text[:max_answer_chars]}")
        return "\n".join(lines)

    # ───────────────────────── summarization (background) ─────────────────────────

    async def summarize_if_needed(self, session_id: int) -> None:
        try:
            await self._summarize(session_id)
        except Exception:
            logger.exception("History summarization failed")

    async def _summarize(self, session_id: int) -> None:
        keep = self.app_settings.HISTORY_RECENT_TURNS
        max_chars = self.app_settings.HISTORY_SUMMARY_MAX_CHARS

        session = await self.session_model.get_session_by_id(session_id)
        if session is None:
            return

        pending = await self.question_model.get_unsummarized_questions(
            session_id=session.id, after_id=session.summarized_until_question_id,
        )
        if len(pending) <= keep:
            return
        overflow = pending[:len(pending) - keep]          # everything except the last `keep` turns

        prompt = self.template_parser.get("chat", "summary_prompt", {
            "max_chars": max_chars,
            "previous_summary": session.summary or "(none)",
            "new_turns": self.format_turns(overflow, max_answer_chars=800),
        })
        new_summary = await asyncio.to_thread(
            self.generation_client.generate_text,
            message=prompt, chat_history=[], max_output_tokens=700, temperature=0.0,
        )
        if not new_summary or not new_summary.strip():
            logger.warning("Empty summary returned; turns stay unsummarized")
            return                                         # never advance on failure: no turn is lost

        updated = await self.session_model.update_summary(
            session_id=session.id,
            expected_version=session.summary_version,
            summary=" ".join(new_summary.split())[:max_chars],
            summarized_until_question_id=overflow[-1].id,
        )
        if not updated:
            logger.info("Summary changed concurrently; will retry on the next turn")