import asyncio
import json

import pytest

from api.request_limits import RequestBudget
from modelforge.data import ValidationError
from modelforge.predict import prepare_inference_frame


def test_streamed_body_budget_is_checked_before_the_application_receives_data():
    events = iter([
        {"type": "http.request", "body": b"ab", "more_body": True},
        {"type": "http.request", "body": b"cd", "more_body": False},
    ])
    sent = []

    async def receive():
        return next(events)

    async def send(message):
        sent.append(message)

    async def app(scope, receive, send):
        raise AssertionError("An over-budget body reached the application")

    asyncio.run(RequestBudget(app, max_bytes=3)({"type": "http", "headers": []}, receive, send))

    assert sent[0]["status"] == 413
    body = json.loads(sent[1]["body"])
    assert body["error"]["code"] == "request_too_large"
    assert dict(sent[0]["headers"])[b"x-request-id"].decode() == body["error"]["request_id"]


def test_request_budget_replays_the_accepted_body_once():
    events = iter([
        {"type": "http.request", "body": b"ab", "more_body": True},
        {"type": "http.request", "body": b"", "more_body": True},
        {"type": "http.request", "body": b"c", "more_body": False},
        {"type": "http.disconnect"},
    ])
    sent = []

    async def receive():
        return next(events)

    async def send(message):
        sent.append(message)

    async def app(scope, receive, send):
        assert await receive() == {"type": "http.request", "body": b"abc", "more_body": False}
        assert await receive() == {"type": "http.disconnect"}
        await send({"type": "http.response.start", "status": 204, "headers": []})

    scope = {"type": "http", "headers": []}
    asyncio.run(RequestBudget(app, max_bytes=3)(scope, receive, send))

    assert sent[0]["status"] == 204
    assert dict(sent[0]["headers"])[b"x-request-id"].decode() == scope["state"]["request_id"]


def test_prediction_rejects_values_outside_the_supported_float_range():
    bundle = {"schema": {"feature_names": ["amount"], "feature_kinds": [["amount", "numeric"]]}}
    with pytest.raises(ValidationError, match="Invalid numeric value for amount"):
        prepare_inference_frame(bundle, [{"amount": 10**400}])
