from app.ai_base import AIResult, AIService
from app.prompts.summarization import SYSTEM_PROMPT
from app.schemas.summarize import Summary, SummaryRequest


class Summarizer:
    """Service for structured document summarization."""

    def __init__(self, ai: AIService) -> None:
        self._ai = ai

    async def summarize(self, request: SummaryRequest) -> AIResult[Summary]:
        """Summarize input text according to requested style and constraints."""
        instructions = [
            SYSTEM_PROMPT,
            f"Summary style: {request.style.value}.",
            f"Use at most {request.max_bullet_points} key points.",
        ]
        if not request.include_action_items:
            instructions.append("Do not include action items.")
        return await self._ai.structured_completion(
            system_prompt="\n".join(instructions),
            user_prompt=request.text,
            response_model=Summary,
            temperature=0.1,
            utility="summarize",
        )
