import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.ai_base import AIResult
from app.schemas.summarize import Summary, SummaryRequest, SummaryStyle
from app.services.summarizer import Summarizer
from tests.conftest import FakeOpenCodeService


def test_summarize_returns_structured_result(client: TestClient) -> None:
    response = client.post(
        "/v1/summarize",
        json={
            "text": "This is a sufficiently long test document for summarization. " * 5,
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


def test_summarize_rejects_short_or_blank_or_invalid_inputs(client: TestClient) -> None:
    short_resp = client.post("/v1/summarize", json={"text": "Too short."})
    assert short_resp.status_code == 422

    blank_resp = client.post("/v1/summarize", json={"text": " " * 60})
    assert blank_resp.status_code == 422

    enum_resp = client.post(
        "/v1/summarize",
        json={"text": "A" * 60, "style": "invalid_style"},
    )
    assert enum_resp.status_code == 422

    bullets_resp = client.post(
        "/v1/summarize",
        json={"text": "A" * 60, "max_bullet_points": 99},
    )
    assert bullets_resp.status_code == 422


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
        text="This document contains enough characters to pass validation cleanly.",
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
