"""Read-only access to the saved backtest robustness study (Phase 9.3c).

`scripts/backtest_study.py` writes reports/backtest_study.json offline (19 variants, five
crisis windows and the 2025+ period, each with bootstrap intervals). It takes minutes and
needs every price series, so the API never recomputes it: GET /backtest/study serves the
saved file as-is, and the dashboard shows the same numbers the README quotes.
"""
import json
from pathlib import Path
from typing import Any, Optional

DEFAULT_STUDY_PATH = Path(__file__).resolve().parents[3] / "reports" / "backtest_study.json"

REQUIRED_KEYS = ("generated_at", "variants", "sub_periods", "holdout")


class StudyReportMissing(Exception):
    """The study file has not been generated (or is unreadable)."""


def load_study_report(path: Optional[Path] = None) -> dict[str, Any]:
    path = Path(path) if path is not None else DEFAULT_STUDY_PATH
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise StudyReportMissing(
            "The backtest study has not been generated. Run `python -m scripts.backtest_study`."
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise StudyReportMissing(f"The backtest study file could not be read: {exc}") from exc
    missing = [k for k in REQUIRED_KEYS if k not in report]
    if missing:
        raise StudyReportMissing(f"The backtest study file is missing {', '.join(missing)}.")
    return report
