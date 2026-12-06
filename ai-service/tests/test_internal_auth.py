"""Service-to-service authentication: the shared secret guards every route but /health."""
from types import SimpleNamespace

import pytest

from shared import security


@pytest.fixture
def with_key(monkeypatch):
    monkeypatch.setattr(security, "get_settings", lambda: SimpleNamespace(internal_api_key="s3cret-value"))


async def test_no_key_configured_means_open_for_local_development(client):
    assert (await client.get("/health")).status_code == 200
    assert (await client.post("/backtest", json={"risk_lambda": 0})).status_code == 422  # reached validation


async def test_health_stays_open_when_a_key_is_configured(client, with_key):
    assert (await client.get("/health")).status_code == 200


@pytest.mark.parametrize("path", ["/backtest", "/simulate", "/explain/allocation", "/chat/what-if", "/optimize"])
async def test_every_other_route_rejects_a_missing_key(client, with_key, path):
    res = await client.post(path, json={})
    assert res.status_code == 401 and res.json() == {"detail": "Unauthorized"}


async def test_a_wrong_key_is_rejected_and_the_right_key_passes_through(client, with_key):
    wrong = await client.post("/backtest", json={"risk_lambda": 0}, headers={"X-Internal-Key": "nope"})
    assert wrong.status_code == 401
    right = await client.post("/backtest", json={"risk_lambda": 0}, headers={"X-Internal-Key": "s3cret-value"})
    assert right.status_code == 422  # authenticated, then rejected by input validation


async def test_get_routes_are_guarded_too(client, with_key):
    assert (await client.get("/forecast/model")).status_code == 401
