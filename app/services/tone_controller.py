from app.ai_base import AIResult, AIService
from app.prompts.tone import SYSTEM_PROMPT
from app.schemas.tone import ToneRequest, ToneRewrite


class ToneController:
    """Service for rewriting text into a target tone and audience register."""

    def __init__(self, ai: AIService) -> None:
        self._ai = ai

    async def rewrite(self, request: ToneRequest) -> AIResult[ToneRewrite]:
        """Rewrite text in the requested tone while tracking changes made."""
        user_prompt = (
            f"Rewrite the text in a {request.target_tone.value} tone.\n"
            f"Audience: {request.audience or 'general professional audience'}\n"
            f"Maximum words: {request.max_words or 'no limit'}\n"
            f"Preserve facts exactly: {request.preserve_facts}\n\n"
            "Text:\n"
            f"{request.text}"
        )
        return await self._ai.structured_completion(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=ToneRewrite,
            temperature=0.4,
            utility="tone",
        )
