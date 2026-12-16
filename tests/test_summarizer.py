import io

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from pypdf import PdfWriter

from app.ai_base import AIResult
from app.extractors import ContentExtractor, ExtractedContent
from app.schemas.summarize import Summary, SummaryRequest, SummaryStyle
from app.services.summarizer import Summarizer
from tests.conftest import FakeOpenCodeService


def test_summarize_returns_structured_result(client: TestClient) -> None:
    response = client.post(
        "/v1/summarize",
        json={
            "text": "Short note.",
            "style": "brief",
            "max_bullet_points": 3,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["result"]["title"] == "Test summary"
    assert body["usage"]["input_tokens"] == 120
    assert body["usage"]["output_tokens"] == 45
    assert body["usage"]["total_tokens"] == 165
    assert body["usage"]["model"] == "opencode/deepseek-v4.1-flash-free"


def test_summarize_accepts_short_urls_and_rejects_blank_or_invalid_inputs(
    client: TestClient,
) -> None:
    short_url_resp = client.post(
        "/v1/summarize",
        json={"text": "https://youtu.be/dQw4w9WgXcQ"},
    )
    assert short_url_resp.status_code == 200

    blank_resp = client.post("/v1/summarize", json={"text": " " * 10})
    assert blank_resp.status_code == 422

    empty_resp = client.post("/v1/summarize", json={"text": ""})
    assert empty_resp.status_code == 422

    enum_resp = client.post(
        "/v1/summarize",
        json={"text": "Hello", "style": "invalid_style"},
    )
    assert enum_resp.status_code == 422

    bullets_resp = client.post(
        "/v1/summarize",
        json={"text": "Hello", "max_bullet_points": 99},
    )
    assert bullets_resp.status_code == 422


def test_summarize_file_endpoint_handles_pdf_and_rejects_non_pdf(client: TestClient) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)

    ok_resp = client.post(
        "/v1/summarize/file",
        files={"file": ("report.pdf", buf.getvalue(), "application/pdf")},
        data={"style": "executive", "max_bullet_points": "4", "include_action_items": "false"},
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["result"]["title"] == "PDF: report.pdf"
    assert body["result"]["source_type"] == "pdf"
    assert body["result"]["action_items"] == []

    bad_resp = client.post(
        "/v1/summarize/file",
        files={"file": ("notes.txt", b"plain text not pdf", "text/plain")},
    )
    assert bad_resp.status_code == 422
    assert bad_resp.json()["error"]["code"] == "ContentExtractionError"


def test_summary_request_rejects_oversized_text() -> None:
    with pytest.raises(ValidationError):
        SummaryRequest(text="x" * 100_001)


async def test_summarizer_service_constructs_prompt_and_respects_flags() -> None:
    expected = Summary(
        title="Quarterly Update",
        summary="Revenue increased steadily.",
        key_points=["Revenue +12%"],
        action_items=[],
        topics=["finance"],
        confidence=0.9,
    )
    fake_ai = FakeOpenCodeService(
        AIResult(
            data=expected,
            input_tokens=50,
            output_tokens=20,
            total_tokens=70,
            model="opencode/deepseek-v4.1-flash-free",
        )
    )
    service = Summarizer(fake_ai)
    req = SummaryRequest(
        text="Short plain text note.",
        style=SummaryStyle.EXECUTIVE,
        max_bullet_points=4,
        include_action_items=False,
    )

    result = await service.summarize(req)

    assert result.data == expected
    assert len(fake_ai.calls) == 1
    call = fake_ai.calls[0]
    assert call["temperature"] == 0.1
    assert call["utility"] == "summarize"
    assert call["response_model"] is Summary
    assert "Summary style: executive." in call["system_prompt"]
    assert "Use at most 4 key points." in call["system_prompt"]
    assert "Do not include action items." in call["system_prompt"]
    assert call["user_prompt"] == req.text


async def test_summarizer_service_enriches_extracted_url_metadata() -> None:
    expected = Summary(
        title="Video Overview",
        summary="Talk covers async FastAPI.",
        key_points=["Async FastAPI"],
        action_items=[],
        topics=["fastapi"],
        confidence=0.9,
    )
    fake_ai = FakeOpenCodeService(
        AIResult(
            data=expected,
            input_tokens=80,
            output_tokens=30,
            total_tokens=110,
            model="opencode/deepseek-v4.1-flash-free",
        )
    )

    class _StubExtractor(ContentExtractor):
        async def extract_from_input(
            self, raw_input: str, *, max_chars: int = 90_000
        ) -> ExtractedContent:
            return ExtractedContent(
                text="Transcript content about FastAPI.",
                source_type="youtube",
                source_url=raw_input,
                title="FastAPI Deep Dive",
            )

    service = Summarizer(fake_ai, extractor=_StubExtractor())
    result = await service.summarize(SummaryRequest(text="https://youtu.be/dQw4w9WgXcQ"))

    assert result.data.source_type == "youtube"
    assert result.data.source_url == "https://youtu.be/dQw4w9WgXcQ"
    assert "Source type: youtube" in fake_ai.calls[0]["user_prompt"]
    assert "Source title: FastAPI Deep Dive" in fake_ai.calls[0]["user_prompt"]
    assert "Transcript content about FastAPI." in fake_ai.calls[0]["user_prompt"]
