import logging
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routers import event_logging
from app.user_agent import is_bot_user_agent


@pytest.mark.parametrize(
    ("user_agent", "expected"),
    [
        ("Mozilla/5.0 Chrome/131.0 Safari/537.36", False),
        ("Mozilla/5.0 (compatible; Googlebot/2.1)", True),
        ("HeadlessChrome/131.0", True),
        ("curl/8.5.0", True),
    ],
)
def test_is_bot_user_agent(user_agent, expected):
    assert is_bot_user_agent(user_agent) is expected


def test_click_event_logs_server_derived_user_agent_and_new_relic_attributes(monkeypatch, caplog):
    captured_attributes = []
    monkeypatch.setattr(
        event_logging,
        "newrelic_agent",
        SimpleNamespace(add_custom_attribute=lambda key, value: captured_attributes.append((key, value))),
    )
    app = FastAPI()
    app.include_router(event_logging.router)
    caplog.set_level(logging.INFO, logger="app.routers.event_logging")

    response = TestClient(app).post(
        "/log/click",
        headers={
            "X-Session-Id": "session-1",
            "X-Client-User-Agent": "Googlebot/2.1",
        },
        json={
            "event_type": "page_view",
            "session_id": "session-1",
            "page": "/",
            "metadata": {"referrer": "search.example"},
        },
    )

    assert response.status_code == 200
    assert "Metadata: {'referrer': 'search.example', 'user_agent': 'Googlebot/2.1', 'is_bot': True}" in caplog.text
    assert captured_attributes == [("is_bot", True)]


def test_click_event_does_not_trust_client_supplied_user_agent_metadata(monkeypatch, caplog):
    captured_attributes = []
    monkeypatch.setattr(
        event_logging,
        "newrelic_agent",
        SimpleNamespace(add_custom_attribute=lambda key, value: captured_attributes.append((key, value))),
    )
    app = FastAPI()
    app.include_router(event_logging.router)
    caplog.set_level(logging.INFO, logger="app.routers.event_logging")

    response = TestClient(app).post(
        "/log/click",
        headers={"X-Session-Id": "session-2"},
        json={
            "event_type": "page_view",
            "session_id": "session-2",
            "page": "/",
            "metadata": {"user_agent": "FakeBot", "is_bot": True},
        },
    )

    assert response.status_code == 200
    assert "FakeBot" not in caplog.text
    assert "is_bot" not in caplog.text
    assert captured_attributes == []
