from fastapi.testclient import TestClient

from app.ai_base import AIResult
from app.schemas.tickets import Department, Priority, TicketClassification, TicketRequest
from app.services.ticket_router import TicketRouter
from tests.conftest import FakeOpenCodeService


def test_ticket_route_returns_structured_result(client: TestClient) -> None:
    response = client.post(
        "/v1/tickets/route",
        json={
            "subject": "502 errors in production",
            "body": "Our production webhooks started returning 502 errors 10 minutes ago.",
            "customer_plan": "enterprise",
            "customer_is_enterprise": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["result"]["department"] == "technical_support"
    assert body["result"]["priority"] == "high"
    assert body["usage"]["total_tokens"] == 155


def test_ticket_route_validates_inputs(client: TestClient) -> None:
    short_subject = client.post(
        "/v1/tickets/route",
        json={"subject": "Hi", "body": "Long enough body text here."},
    )
    assert short_subject.status_code == 422

    short_body = client.post(
        "/v1/tickets/route",
        json={"subject": "Valid subject", "body": "short"},
    )
    assert short_body.status_code == 422

    blank_body = client.post(
        "/v1/tickets/route",
        json={"subject": "Valid subject", "body": "          "},
    )
    assert blank_body.status_code == 422


async def test_ticket_router_service_uses_deterministic_temperature() -> None:
    expected = TicketClassification(
        department=Department.ACCOUNT_SECURITY,
        priority=Priority.URGENT,
        category="unauthorized_access",
        confidence=0.98,
        summary="Suspected account compromise",
        routing_rationale="Reports unrecognized login from unknown IP.",
        suggested_first_response="We have escalated this immediately to our security team.",
        escalation_required=True,
    )
    fake_ai = FakeOpenCodeService(
        AIResult(
            data=expected,
            input_tokens=60,
            output_tokens=40,
            total_tokens=100,
            model="opencode/deepseek-v4.1-flash-free",
        )
    )
    service = TicketRouter(fake_ai)
    req = TicketRequest(
        subject="Unrecognized login alert",
        body="Someone logged into our admin account from an unknown location.",
        customer_plan="pro",
        customer_is_enterprise=True,
    )

    result = await service.route(req)

    assert result.data == expected
    call = fake_ai.calls[0]
    assert call["temperature"] == 0.0
    assert call["utility"] == "ticket_route"
    assert call["response_model"] is TicketClassification
    assert "Customer plan: pro" in call["user_prompt"]
    assert "Enterprise customer: True" in call["user_prompt"]
