"""9.6c: guard evidence (pinned outcomes) and the evidence summary served to the app."""
import pytest

from modules.evidence import EvidenceUnavailable, build_evidence
from modules.evidence.internal import service as evidence_service
from modules.explainability import evaluate_guard_cases

EXPECTED_OUTCOMES = {
    "paraphrase": "correctly allowed",
    "extra_decimals": "correctly allowed",
    "indian_grouping": "correctly allowed",
    "invented": "caught",
    "misquoted": "caught",
    "user_injected": "caught",
    "unknown_year": "caught",
    "derived_sum": "false alarm (strict by design)",
    "unit_change": "false alarm (strict by design)",
    "sign_flip": "missed (known gap)",
    "wrong_asset": "missed (known gap)",
    "spelled_out": "missed (known gap)",
    "causal_claim": "missed (known gap)",
}


def test_guard_outcomes_are_pinned():
    ev = evaluate_guard_cases()
    assert {c["id"]: c["outcome"] for c in ev["cases"]} == EXPECTED_OUTCOMES
    for c in ev["cases"]:
        assert c["guard_flagged"] == bool(c["unmatched_numbers"])
    assert sum(ev["counts"].values()) == len(EXPECTED_OUTCOMES)
    assert "not caught" in ev["not_caught"].lower() or "not caught" in ev["not_caught"]


def test_evidence_summary_is_built_from_the_reports():
    ev = build_evidence()
    assert [c["id"] for c in ev["claims"]] == ["volatility", "returns", "drawdown", "sharpe", "baselines"]
    for c in ev["claims"]:
        assert isinstance(c["supported"], bool) and c["statement"] and c["source"]

    import json
    bt = json.loads((evidence_service.DEFAULT_REPORTS_DIR / "backtest_main.json").read_text(encoding="utf-8"))
    platform = next(s for s in bt["strategies"] if s["id"] == "platform")["metrics"]
    drawdown = next(c for c in ev["claims"] if c["id"] == "drawdown")
    assert f"{platform['max_drawdown'] * 100:.1f}%" in drawdown["statement"]

    rep = ev["reproducibility"]
    assert len(rep["tables"]) == 8 and len(rep["figures"]) == 6
    for item in rep["tables"] + rep["figures"]:
        local = evidence_service.DEFAULT_REPORTS_DIR / item["url"].split("/ai-service/reports/")[1]
        assert local.exists(), f"linked file missing: {local}"
    assert ev["guard"]["counts"]["missed (known gap)"] == 4


def test_missing_reports_raise(tmp_path):
    with pytest.raises(EvidenceUnavailable, match="not found"):
        build_evidence(tmp_path)


async def test_evidence_endpoint(client, monkeypatch, tmp_path):
    res = await client.get("/evidence")
    assert res.status_code == 200
    assert len(res.json()["claims"]) == 5
    monkeypatch.setattr(evidence_service, "DEFAULT_REPORTS_DIR", tmp_path)
    res = await client.get("/evidence")
    assert res.status_code == 404
