from fastapi.testclient import TestClient

from app.ai_base import AIResult
from app.schemas.code import CodeAssistance, CodeRequest, CodeTask
from app.services.code_assistant import CodeAssistant
from tests.conftest import FakeOpenCodeService


def test_code_assist_returns_structured_result(client: TestClient) -> None:
    response = client.post(
        "/v1/code/assist",
        json={
            "task": "generate",
            "language": "python",
            "instructions": "Write a typed function to add two integers.",
            "target_python_version": "3.11",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert "Handled generate for python." in body["result"]["explanation"]
    assert body["result"]["tests"] == ["assert add(1, 2) == 3"]
    assert body["usage"]["total_tokens"] == 185


def test_code_assist_validates_inputs(client: TestClient) -> None:
    bad_task = client.post(
        "/v1/code/assist",
        json={"task": "deploy", "language": "python", "instructions": "Deploy app"},
    )
    assert bad_task.status_code == 422

    short_instructions = client.post(
        "/v1/code/assist",
        json={"task": "debug", "language": "python", "instructions": "fix"},
    )
    assert short_instructions.status_code == 422

    blank_language = client.post(
        "/v1/code/assist",
        json={"task": "explain", "language": "   ", "instructions": "Explain this snippet"},
    )
    assert blank_language.status_code == 422


async def test_code_assistant_service_includes_optional_sections() -> None:
    expected = CodeAssistance(
        explanation="Fixed ZeroDivisionError when denominator is 0.",
        code=(
            "def divide(a: float, b: float) -> float:\n"
            "    if b == 0:\n"
            "        raise ValueError('b cannot be 0')\n"
            "    return a / b\n"
        ),
        issues=["Missing zero guard"],
        improvements=["Raise explicit ValueError"],
        tests=["pytest.raises(ValueError)"],
        security_notes=[],
    )
    fake_ai = FakeOpenCodeService(
        AIResult(
            data=expected,
            input_tokens=90,
            output_tokens=50,
            total_tokens=140,
            model="opencode/deepseek-v4.1-flash-free",
        )
    )
    service = CodeAssistant(fake_ai)
    req = CodeRequest(
        task=CodeTask.DEBUG,
        language="python",
        instructions="Fix division by zero crash in helper.",
        code="def divide(a, b): return a / b",
        error_message="ZeroDivisionError: division by zero",
        target_python_version="3.11",
    )

    result = await service.assist(req)

    assert result.data == expected
    call = fake_ai.calls[0]
    assert call["temperature"] == 0.2
    assert call["utility"] == "code_assist"
    assert call["response_model"] is CodeAssistance
    assert "Target Python version: 3.11" in call["user_prompt"]
    assert "Existing code:\n```python" in call["user_prompt"]
    assert "Error message:\nZeroDivisionError: division by zero" in call["user_prompt"]
