from fastapi import APIRouter, Depends, status

from app.dependencies import enforce_tenant_limits, get_tone_controller, get_usage_tracker
from app.schemas.common import AIResponse
from app.schemas.tone import ToneRequest, ToneRewrite
from app.services.tone_controller import ToneController
from app.usage import UsageTracker

router = APIRouter(prefix="/v1/tone", tags=["Tone Control"])


@router.post(
    "",
    response_model=AIResponse[ToneRewrite],
    status_code=status.HTTP_200_OK,
    summary="Rewrite content in a selected tone while preserving meaning",
)
async def rewrite_tone(
    request: ToneRequest,
    tenant_id: str = Depends(enforce_tenant_limits),
    tracker: UsageTracker = Depends(get_usage_tracker),
    tone_controller: ToneController = Depends(get_tone_controller),
) -> AIResponse[ToneRewrite]:
    """Rewrite text into the requested tone and return usage metrics."""
    ai_result = await tone_controller.rewrite(request)
    usage = ai_result.to_usage()
    await tracker.record(tenant_id, "tone", usage)
    return AIResponse(result=ai_result.data, usage=usage)
