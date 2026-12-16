from app.ai_base import AIResult, AIService
from app.prompts.translation import SYSTEM_PROMPT
from app.schemas.translate import Translation, TranslationRequest


class Translator:
    """Service for terminology-controlled translation."""

    def __init__(self, ai: AIService) -> None:
        self._ai = ai

    async def translate(self, request: TranslationRequest) -> AIResult[Translation]:
        """Translate text while preserving formatting and glossary terms."""
        glossary = "\n".join(
            f"- {source} => {target}" for source, target in request.glossary.items()
        )
        user_prompt = (
            "Translate the following text.\n"
            f"Target language: {request.target_language}\n"
            f"Source language: {request.source_language or 'detect automatically'}\n"
            f"Formality: {request.formality.value}\n"
            f"Preserve formatting: {request.preserve_formatting}\n"
            "Preferred terminology:\n"
            f"{glossary or 'None'}\n\n"
            "Text:\n"
            f"{request.text}"
        )
        return await self._ai.structured_completion(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=Translation,
            temperature=0.1,
            utility="translate",
        )
