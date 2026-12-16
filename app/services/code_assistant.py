from app.ai_base import AIResult, AIService
from app.prompts.coding import SYSTEM_PROMPT
from app.schemas.code import CodeAssistance, CodeRequest


class CodeAssistant:
    """Service for structured code generation, explanation, debugging, and improvement."""

    def __init__(self, ai: AIService) -> None:
        self._ai = ai

    async def assist(self, request: CodeRequest) -> AIResult[CodeAssistance]:
        """Perform the requested code task and return structured guidance."""
        sections = [
            f"Task: {request.task.value}",
            f"Language: {request.language}",
        ]
        if request.target_python_version:
            sections.append(f"Target Python version: {request.target_python_version}")
        sections.append(f"Instructions:\n{request.instructions}")
        if request.code:
            sections.append(f"Existing code:\n```{request.language}\n{request.code}\n```")
        if request.error_message:
            sections.append(f"Error message:\n{request.error_message}")
        return await self._ai.structured_completion(
            system_prompt=SYSTEM_PROMPT,
            user_prompt="\n\n".join(sections),
            response_model=CodeAssistance,
            temperature=0.2,
            utility="code_assist",
        )
