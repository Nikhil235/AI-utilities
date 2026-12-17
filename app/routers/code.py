from fastapi import APIRouter, Depends, status

from app.dependencies import enforce_tenant_limits, get_code_assistant, get_usage_tracker
from app.schemas.code import CodeAssistance, CodeRequest
from app.schemas.common import AIResponse
from app.services.code_assistant import CodeAssistant
from app.usage import UsageTracker

router = APIRouter(prefix="/v1/code", tags=["Code Assistant"])


@router.post(
    "/assist",
    response_model=AIResponse[CodeAssistance],
    status_code=status.HTTP_200_OK,
    summary="Generate, explain, debug, or improve code",
)
async def assist_code(
    request: CodeRequest,
    tenant_id: str = Depends(enforce_tenant_limits),
    tracker: UsageTracker = Depends(get_usage_tracker),
    code_assistant: CodeAssistant = Depends(get_code_assistant),
) -> AIResponse[CodeAssistance]:
    """Run the code assistant and return structured results with token usage."""
    ai_result = await code_assistant.assist(request)
    usage = ai_result.to_usage()
    await tracker.record(tenant_id, "code_assist", usage)
    return AIResponse(result=ai_result.data, usage=usage)
