from fastapi.testclient import TestClient

from app.ai_base import AIResult
from app.schemas.tone import Tone, ToneRequest, ToneRewrite
from app.services.tone_controller import ToneController
from tests.conftest import FakeOpenCodeService


def test_tone_returns_structured_result(client: TestClient) -> None:
    response = client.post(
        "/v1/tone",
        json={
            "text": "Fix the bug before tomorrow.",
            "target_tone": "empathetic",
            "audience": "engineering team",
            "max_words": 50,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["result"]["rewritten_text"].startswith("(empathetic)")
    assert body["result"]["preserved_meaning"] is True
    assert body["usage"]["total_tokens"] == 105


def test_tone_validates_inputs(client: TestClient) -> None:
    bad_tone = client.post(
        "/v1/tone",
        json={"text": "Hello team", "target_tone": "sarcastic"},
    )
    assert bad_tone.status_code == 422

    bad_max_words = client.post(
        "/v1/tone",
        json={"text": "Hello team", "target_tone": "formal", "max_words": 5},
    )
    assert bad_max_words.status_code == 422

    blank_text = client.post(
        "/v1/tone",
        json={"text": "   ", "target_tone": "formal"},
    )
    assert blank_text.status_code == 422


async def test_tone_controller_service_builds_prompt() -> None:
    expected = ToneRewrite(
        rewritten_text="Could we please prioritize resolving this issue by tomorrow?",
        changes_made=["Softened imperative phrasing"],
        preserved_meaning=True,
    )
    fake_ai = FakeOpenCodeService(
        AIResult(
            data=expected,
            input_tokens=30,
            output_tokens=20,
            total_tokens=50,
            model="opencode/deepseek-v4.1-flash-free",
        )
    )
    service = ToneController(fake_ai)
    req = ToneRequest(
        text="Fix this by tomorrow.",
        target_tone=Tone.PROFESSIONAL,
        audience="executive stakeholders",
        max_words=25,
        preserve_facts=True,
    )

    result = await service.rewrite(req)

    assert result.data == expected
    call = fake_ai.calls[0]
    assert call["temperature"] == 0.4
    assert call["utility"] == "tone"
    assert call["response_model"] is ToneRewrite
    assert "professional tone" in call["user_prompt"]
    assert "Audience: executive stakeholders" in call["user_prompt"]
    assert "Maximum words: 25" in call["user_prompt"]
    assert "Preserve facts exactly: True" in call["user_prompt"]
