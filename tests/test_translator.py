from fastapi.testclient import TestClient

from app.ai_base import AIResult
from app.schemas.translate import Formality, Translation, TranslationRequest
from app.services.translator import Translator
from tests.conftest import FakeOpenCodeService


def test_translate_returns_structured_result(client: TestClient) -> None:
    response = client.post(
        "/v1/translate",
        json={
            "text": "Deploy the FastAPI service to staging.",
            "target_language": "Spanish",
            "formality": "formal",
            "glossary": {"staging": "entorno de pruebas"},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["result"]["translated_text"].startswith("[Spanish]")
    assert body["result"]["detected_source_language"] == "en"
    assert body["usage"]["total_tokens"] == 110


def test_translate_validates_inputs(client: TestClient) -> None:
    blank_text = client.post(
        "/v1/translate",
        json={"text": "   ", "target_language": "French"},
    )
    assert blank_text.status_code == 422

    short_lang = client.post(
        "/v1/translate",
        json={"text": "Hello", "target_language": "F"},
    )
    assert short_lang.status_code == 422

    bad_formality = client.post(
        "/v1/translate",
        json={"text": "Hello", "target_language": "French", "formality": "slang"},
    )
    assert bad_formality.status_code == 422


async def test_translator_service_formats_glossary_and_options() -> None:
    expected = Translation(
        translated_text="Desplegar el servicio.",
        detected_source_language="en",
        notes=[],
    )
    fake_ai = FakeOpenCodeService(
        AIResult(
            data=expected,
            input_tokens=40,
            output_tokens=15,
            total_tokens=55,
            model="opencode/deepseek-v4.1-flash-free",
        )
    )
    service = Translator(fake_ai)
    req = TranslationRequest(
        text="Deploy the service.",
        target_language="Spanish",
        source_language=None,
        formality=Formality.FORMAL,
        preserve_formatting=True,
        glossary={"service": "servicio", "deploy": "desplegar"},
    )

    result = await service.translate(req)

    assert result.data == expected
    call = fake_ai.calls[0]
    assert call["temperature"] == 0.1
    assert call["utility"] == "translate"
    assert call["response_model"] is Translation
    assert "Target language: Spanish" in call["user_prompt"]
    assert "Source language: detect automatically" in call["user_prompt"]
    assert "Formality: formal" in call["user_prompt"]
    assert "- service => servicio" in call["user_prompt"]
    assert "- deploy => desplegar" in call["user_prompt"]
