from app.ai_base import AIResult, AIService
from app.prompts.routing import SYSTEM_PROMPT
from app.schemas.tickets import TicketClassification, TicketRequest


class TicketRouter:
    """Service for deterministic support ticket triage and routing."""

    def __init__(self, ai: AIService) -> None:
        self._ai = ai

    async def route(self, request: TicketRequest) -> AIResult[TicketClassification]:
        """Classify ticket department, priority, escalation need, and first reply."""
        user_prompt = (
            "Classify and route this support ticket.\n"
            f"Subject: {request.subject}\n"
            f"Customer plan: {request.customer_plan or 'unknown'}\n"
            f"Enterprise customer: {request.customer_is_enterprise}\n\n"
            "Ticket body:\n"
            f"{request.body}"
        )
        return await self._ai.structured_completion(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=TicketClassification,
            temperature=0.0,
            utility="ticket_route",
        )
