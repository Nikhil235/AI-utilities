from fastapi import APIRouter, Depends, status

from app.dependencies import enforce_tenant_limits, get_summarizer, get_usage_tracker
from app.schemas.common import AIResponse
from app.schemas.summarize import Summary, SummaryRequest
from app.services.summarizer import Summarizer
from app.usage import UsageTracker

router = APIRouter(prefix="/v1/summarize", tags=["Summarization"])


@router.post(
    "",
    response_model=AIResponse[Summary],
    status_code=status.HTTP_200_OK,
    summary="Summarize a document, article, or conversation",
)
async def summarize(
    request: SummaryRequest,
    tenant_id: str = Depends(enforce_tenant_limits),
    tracker: UsageTracker = Depends(get_usage_tracker),
    summarizer: Summarizer = Depends(get_summarizer),
) -> AIResponse[Summary]:
    """Summarize text and return structured summary data with token usage."""
    ai_result = await summarizer.summarize(request)
    usage = ai_result.to_usage()
    tracker.record(tenant_id, "summarize", usage)
    return AIResponse(result=ai_result.data, usage=usage)
