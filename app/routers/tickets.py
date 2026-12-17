from fastapi import APIRouter, Depends, status

from app.dependencies import enforce_tenant_limits, get_ticket_router, get_usage_tracker
from app.schemas.common import AIResponse
from app.schemas.tickets import TicketClassification, TicketRequest
from app.services.ticket_router import TicketRouter
from app.usage import UsageTracker

router = APIRouter(prefix="/v1/tickets", tags=["Ticket Routing"])


@router.post(
    "/route",
    response_model=AIResponse[TicketClassification],
    status_code=status.HTTP_200_OK,
    summary="Classify, prioritize, and route a support ticket",
)
async def route_ticket(
    request: TicketRequest,
    tenant_id: str = Depends(enforce_tenant_limits),
    tracker: UsageTracker = Depends(get_usage_tracker),
    ticket_router: TicketRouter = Depends(get_ticket_router),
) -> AIResponse[TicketClassification]:
    """Classify a support ticket and return routing details with token usage."""
    ai_result = await ticket_router.route(request)
    usage = ai_result.to_usage()
    await tracker.record(tenant_id, "ticket_route", usage)
    return AIResponse(result=ai_result.data, usage=usage)
