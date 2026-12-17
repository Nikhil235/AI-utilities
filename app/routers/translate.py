from fastapi import APIRouter, Depends, status

from app.dependencies import enforce_tenant_limits, get_translator, get_usage_tracker
from app.schemas.common import AIResponse
from app.schemas.translate import Translation, TranslationRequest
from app.services.translator import Translator
from app.usage import UsageTracker

router = APIRouter(prefix="/v1/translate", tags=["Translation"])


@router.post(
    "",
    response_model=AIResponse[Translation],
    status_code=status.HTTP_200_OK,
    summary="Translate text with terminology and formatting controls",
)
async def translate(
    request: TranslationRequest,
    tenant_id: str = Depends(enforce_tenant_limits),
    tracker: UsageTracker = Depends(get_usage_tracker),
    translator: Translator = Depends(get_translator),
) -> AIResponse[Translation]:
    """Translate text and return structured translation metadata with token usage."""
    ai_result = await translator.translate(request)
    usage = ai_result.to_usage()
    await tracker.record(tenant_id, "translate", usage)
    return AIResponse(result=ai_result.data, usage=usage)
