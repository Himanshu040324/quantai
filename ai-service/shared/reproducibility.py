"""Reproducibility helpers (Phase 9.4a): fixed seeds, a content hash of the input data, and a
run manifest recorded in every study report.

A report is reproducible when a reader can see exactly what produced it: the code (git commit and
whether the working tree had uncommitted changes), the libraries (versions), the randomness
(seeds) and the data (a SHA-256 of the price bars actually used). `build_run_manifest` gathers all
four; each study script stores the result under "run_manifest" in its JSON report.

The data hash is computed from a canonical CSV of the bars (sorted by ticker then date, floats in
Python's shortest round-trip form), so the same prices give the same hash whether they came from
MongoDB or from a saved snapshot.
"""
from __future__ import annotations

import hashlib
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

# Every fixed seed in the offline pipeline, in one place so the manifest can state them.
# The code paths below take these values as their defaults; changing one here does not change
# them (they are pinned at the call sites so tests catch drift), it documents them.
STUDY_SEEDS: dict[str, int] = {
    "global": 42,  # random / numpy legacy / torch, set by set_global_seeds
    "block_bootstrap": 42,  # paired moving-block bootstrap (backtest, walk-forward, ML study)
    "xgboost": 42,  # XgbParams.seed -> random_state
    "perturbed_prior": 7,  # backtest study's +/-30% reference-mix perturbation
}

# Libraries whose version can change a number in a report.
TRACKED_PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn", "xgboost", "cvxpy", "yfinance", "torch",
    "transformers", "pydantic", "fastapi", "motor",
)

# Canonical column order for price bars (what snapshots store and what the hash covers).
BAR_COLUMNS = ("open", "high", "low", "close", "adj_close", "volume")


def set_global_seeds(seed: int = STUDY_SEEDS["global"]) -> int:
    """Seed every global random source the pipeline could touch. Returns the seed.

    Code that needs randomness should still pass an explicit seed / Generator (all study code
    does); this guards against a library falling back to global state. PYTHONHASHSEED only
    affects child processes, so it is set for them and recorded, not relied on.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:  # torch is an optional, offline-only dependency
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
    except ImportError:
        pass
    return seed


def canonical_bars_csv(frames: Mapping[str, pd.DataFrame]) -> bytes:
    """One long CSV (ticker, date, BAR_COLUMNS) sorted by ticker then date, as UTF-8 bytes."""
    parts = []
    for ticker in sorted(frames):
        f = frames[ticker]
        missing = [c for c in BAR_COLUMNS if c not in f.columns]
        if missing:
            raise ValueError(f"{ticker}: bars are missing columns {missing}")
        out = f.loc[:, list(BAR_COLUMNS)].sort_index().copy()
        out.insert(0, "date", pd.DatetimeIndex(out.index).strftime("%Y-%m-%d"))
        out.insert(0, "ticker", ticker)
        parts.append(out)
    if not parts:
        raise ValueError("no price frames to hash")
    table = pd.concat(parts, ignore_index=True)
    return table.to_csv(index=False, lineterminator="\n").encode("utf-8")


def frame_sha256(frames: Mapping[str, pd.DataFrame]) -> str:
    """SHA-256 of `canonical_bars_csv(frames)`: identical prices give an identical hash."""
    return hashlib.sha256(canonical_bars_csv(frames)).hexdigest()


def package_versions(packages: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, Optional[str]]:
    versions: dict[str, Optional[str]] = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_state(repo: Path = REPO_ROOT) -> dict[str, Any]:
    """Current commit and whether tracked files had uncommitted changes (None if git is absent)."""
    def run(*args: str) -> Optional[str]:
        try:
            done = subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, timeout=10, check=True
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def build_run_manifest(
    script: str,
    *,
    data: Mapping[str, Any],
    seeds: Optional[Mapping[str, int]] = None,
    params: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Everything needed to say what produced a report.

    `data` describes the inputs, at least {"sha256": ..., "source": "mongodb" | "snapshot", ...}.
    """
    if "sha256" not in data or "source" not in data:
        raise ValueError("data must include 'sha256' and 'source'")
    return {
        "script": script,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git": git_state(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "seeds": dict(seeds if seeds is not None else STUDY_SEEDS),
        "data": dict(data),
        "params": dict(params or {}),
    }


def combined_sha256(hashes: Mapping[str, str]) -> str:
    """One hash over several named data hashes (e.g. the INR and listing-currency bars)."""
    text = "\n".join(f"{k}:{hashes[k]}" for k in sorted(hashes))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
