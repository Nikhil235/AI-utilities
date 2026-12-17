from fastapi import APIRouter, Depends, File, Form, UploadFile, status

from app.config import Settings
from app.dependencies import (
    enforce_tenant_limits,
    get_app_settings,
    get_summarizer,
    get_usage_tracker,
)
from app.exceptions import ContentExtractionError, InputTooLargeError
from app.schemas.common import AIResponse
from app.schemas.summarize import Summary, SummaryRequest, SummaryStyle
from app.services.summarizer import Summarizer
from app.usage import UsageTracker

router = APIRouter(prefix="/v1/summarize", tags=["Summarization"])


@router.post(
    "",
    response_model=AIResponse[Summary],
    status_code=status.HTTP_200_OK,
    summary="Summarize text, YouTube videos, research papers, blogs, or PDF links",
)
async def summarize(
    request: SummaryRequest,
    tenant_id: str = Depends(enforce_tenant_limits),
    tracker: UsageTracker = Depends(get_usage_tracker),
    summarizer: Summarizer = Depends(get_summarizer),
) -> AIResponse[Summary]:
    """Summarize text or URL content and return structured summary data with token usage."""
    ai_result = await summarizer.summarize(request)
    usage = ai_result.to_usage()
    await tracker.record(tenant_id, "summarize", usage)
    return AIResponse(result=ai_result.data, usage=usage)


@router.post(
    "/file",
    response_model=AIResponse[Summary],
    status_code=status.HTTP_200_OK,
    summary="Extract and summarize an uploaded PDF file",
)
async def summarize_file(
    file: UploadFile = File(...),
    style: SummaryStyle = Form(default=SummaryStyle.BRIEF),
    max_bullet_points: int = Form(default=5, ge=1, le=15),
    include_action_items: bool = Form(default=True),
    tenant_id: str = Depends(enforce_tenant_limits),
    tracker: UsageTracker = Depends(get_usage_tracker),
    summarizer: Summarizer = Depends(get_summarizer),
    settings: Settings = Depends(get_app_settings),
) -> AIResponse[Summary]:
    """Extract text from an uploaded PDF file and return a structured summary."""
    raw_bytes = await file.read(settings.max_upload_bytes + 1)
    if len(raw_bytes) > settings.max_upload_bytes:
        raise InputTooLargeError(
            f"Uploaded file exceeds the maximum allowed size of {settings.max_upload_bytes} bytes"
        )
    if not raw_bytes:
        raise ContentExtractionError("Uploaded PDF file is empty")

    filename = file.filename or "document.pdf"
    content_type = (file.content_type or "").lower()
    if not (
        filename.lower().endswith(".pdf")
        or content_type == "application/pdf"
        or raw_bytes[:5] == b"%PDF-"
    ):
        raise ContentExtractionError("Only PDF files are supported for upload")

    ai_result = await summarizer.summarize_pdf(
        raw_bytes,
        filename=filename,
        style=style,
        max_bullet_points=max_bullet_points,
        include_action_items=include_action_items,
    )
    usage = ai_result.to_usage()
    await tracker.record(tenant_id, "summarize", usage)
    return AIResponse(result=ai_result.data, usage=usage)
