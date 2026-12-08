"""Price bars for the offline studies, from MongoDB or from a saved, hashed snapshot (Phase 9.4a).

Yahoo Finance revises history (adjusted closes change after dividends and splits, bad ticks are
corrected), so re-running a study months later on live data can move its numbers. A snapshot
freezes the bars: `python -m scripts.snapshot_data` writes them to `data_snapshot/` with a SHA-256
per file, and every study accepts `--snapshot data_snapshot` to read them instead of MongoDB.

Both paths return the same thing: {ticker: DataFrame indexed by date with BAR_COLUMNS}, raw
(before the bad-tick repair, which each study applies itself), plus a description of the data
whose "sha256" is the canonical hash of exactly the bars returned. The same prices give the same
hash whichever path they came from, so a report's manifest pins its inputs.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from modules.market_data import TICKER_UNIVERSE, get_ohlcv_range, get_ohlcv_range_inr
from shared.reproducibility import BAR_COLUMNS, canonical_bars_csv, frame_sha256

CURRENCIES = ("INR", "local")
SNAPSHOT_MANIFEST = "snapshot.json"


class SnapshotError(Exception):
    """The snapshot is missing, incomplete, or its contents do not match the recorded hash."""


def _file_name(currency: str) -> str:
    if currency not in CURRENCIES:
        raise ValueError(f"currency must be one of {CURRENCIES}")
    return f"bars_{currency.lower()}.csv.gz"


def _describe(frames: dict[str, pd.DataFrame], **extra: Any) -> dict[str, Any]:
    last = max(f.index.max() for f in frames.values())
    first = min(f.index.min() for f in frames.values())
    return {
        **extra,
        "sha256": frame_sha256(frames),
        "tickers": sorted(frames),
        "rows": int(sum(len(f) for f in frames.values())),
        "first_date": str(first.date()),
        "last_date": str(last.date()),
    }


async def _from_mongo(currency: str, start: date, end: date, tickers: list[str]) -> dict[str, pd.DataFrame]:
    from shared.db.connection import get_database  # noqa: PLC0415 - only needed on this path

    db = get_database()
    fetch = get_ohlcv_range_inr if currency == "INR" else get_ohlcv_range
    frames = {}
    for ticker in tickers:
        response = await fetch(db, ticker, start, end)
        frames[ticker] = pd.DataFrame(
            {c: [getattr(b, c) for b in response.bars] for c in BAR_COLUMNS},
            index=pd.DatetimeIndex([b.date for b in response.bars]),
        ).sort_index()
    return frames


def _parse(raw_csv: bytes) -> dict[str, pd.DataFrame]:
    table = pd.read_csv(io.BytesIO(raw_csv), float_precision="round_trip")
    frames = {}
    for ticker, part in table.groupby("ticker", sort=True):
        frame = part.drop(columns="ticker").set_index("date")
        frame.index = pd.DatetimeIndex(frame.index)
        frames[str(ticker)] = frame.loc[:, list(BAR_COLUMNS)]
    return frames


def read_snapshot(snapshot_dir: Path, currency: str) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """All bars of one currency from a snapshot, after checking the file against its hash."""
    snapshot_dir = Path(snapshot_dir)
    manifest_path = snapshot_dir / SNAPSHOT_MANIFEST
    if not manifest_path.exists():
        raise SnapshotError(f"{manifest_path} not found; create it with `python -m scripts.snapshot_data`")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest.get("files", {}).get(currency)
    if entry is None:
        raise SnapshotError(f"snapshot has no {currency} bars")
    path = snapshot_dir / entry["file"]
    if not path.exists():
        raise SnapshotError(f"{path} not found")
    raw = gzip.decompress(path.read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    if digest != entry["sha256"]:
        raise SnapshotError(f"{path.name}: content hash {digest[:12]}... does not match the recorded {entry['sha256'][:12]}...")
    return _parse(raw), manifest


async def load_universe_bars(
    currency: str,
    start: date,
    *,
    snapshot: Optional[Path] = None,
    tickers: Optional[list[str]] = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Raw bars for every ticker from `start` on, plus a description including their hash."""
    _file_name(currency)  # validates the currency
    tickers = list(tickers or TICKER_UNIVERSE)
    if snapshot is None:
        frames = await _from_mongo(currency, start, date.today(), tickers)
        return frames, _describe(frames, source="mongodb", currency=currency)

    all_frames, manifest = read_snapshot(snapshot, currency)
    missing = [t for t in tickers if t not in all_frames]
    if missing:
        raise SnapshotError(f"snapshot has no bars for {missing}")
    frames = {t: all_frames[t].loc[pd.Timestamp(start):] for t in tickers}
    return frames, _describe(
        frames,
        source="snapshot",
        currency=currency,
        snapshot_dir=str(Path(snapshot).as_posix()),
        snapshot_created_at=manifest.get("created_at"),
        snapshot_file_sha256=manifest["files"][currency]["sha256"],
    )


def write_snapshot(
    snapshot_dir: Path,
    frames_by_currency: dict[str, dict[str, pd.DataFrame]],
    *,
    start: date,
    source_note: str,
) -> dict[str, Any]:
    """Write bars_<currency>.csv.gz plus snapshot.json (hash of each file's uncompressed CSV)."""
    snapshot_dir = Path(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for currency, frames in frames_by_currency.items():
        raw = canonical_bars_csv(frames)
        name = _file_name(currency)
        # mtime=0 keeps the compressed bytes identical for identical content.
        (snapshot_dir / name).write_bytes(gzip.compress(raw, mtime=0))
        files[currency] = {"file": name, **_describe(frames, currency=currency)}
        assert files[currency]["sha256"] == hashlib.sha256(raw).hexdigest()
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "requested_start": str(start),
        "source": source_note,
        "files": files,
    }
    (snapshot_dir / SNAPSHOT_MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


async def load_bars(
    currency: str, start: date, snapshot: Optional[Path] = None
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """`load_universe_bars`, opening and closing the MongoDB connection only when it is needed."""
    if snapshot is not None:
        return await load_universe_bars(currency, start, snapshot=snapshot)
    from shared.db.connection import close_mongo_connection, connect_to_mongo  # noqa: PLC0415

    await connect_to_mongo()
    try:
        return await load_universe_bars(currency, start)
    finally:
        await close_mongo_connection()


def repaired_frames(frames: dict[str, pd.DataFrame], columns: tuple[str, ...]):
    """Apply the peer-corroborated bad-tick repair to adj_close and keep `columns` on its dates.

    Returns (frames, repairs as "TICKER first..last" strings, kept spikes).
    """
    from modules.market_data import repair_universe_spikes  # noqa: PLC0415

    fixed, found, kept = repair_universe_spikes({t: f["adj_close"] for t, f in frames.items()})
    out = {}
    for t, f in frames.items():
        frame = f.loc[fixed[t].index, list(columns)].copy()
        frame["adj_close"] = fixed[t]
        out[t] = frame
    repairs = [f"{r.ticker} {r.first_date.date()}..{r.last_date.date()}" for r in found]
    return out, repairs, kept


def add_snapshot_argument(parser) -> None:
    parser.add_argument(
        "--snapshot", type=Path, default=None,
        help="read prices from this snapshot directory (see scripts.snapshot_data) instead of MongoDB",
    )
