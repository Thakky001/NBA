"""Committed snapshot timestamps for raw data caches.

Filesystem mtimes are reset whenever a git checkout runs (for example in
GitHub Actions), so they cannot prove that a cache is fresh. Refresh jobs
record the real UTC collection time in a small JSON sidecar committed with
the data. Missing or malformed metadata returns ``None`` so freshness checks
fail closed instead of trusting a checkout timestamp.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterable, Optional

import pandas as pd

METADATA_FILENAME = 'cache_snapshot_meta.json'


def _resolve_raw_dir(raw_dir: Optional[str] = None) -> str:
    if raw_dir:
        return raw_dir
    try:
        from config import RAW_DIR
        return RAW_DIR
    except Exception:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base, 'data', 'raw')


def metadata_path(
    raw_dir: Optional[str] = None,
    metadata_filename: str = METADATA_FILENAME,
) -> str:
    return os.path.join(_resolve_raw_dir(raw_dir), metadata_filename)


def _parse_timestamp(value) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    try:
        ts = pd.Timestamp(value)
    except Exception:
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is None:
        ts = ts.tz_localize('UTC')
    else:
        ts = ts.tz_convert('UTC')
    return ts


def load_metadata(
    raw_dir: Optional[str] = None,
    metadata_filename: str = METADATA_FILENAME,
) -> Dict[str, str]:
    path = metadata_path(raw_dir, metadata_filename)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            payload = json.load(fh)
    except Exception:
        return {}
    datasets = payload.get('datasets') if isinstance(payload, dict) else None
    if not isinstance(datasets, dict):
        return {}
    return {
        str(name): str(ts)
        for name, ts in datasets.items()
        if ts is not None
    }


def merge_metadata_payloads(*payloads) -> Dict[str, object]:
    """Merge metadata documents, keeping the newest timestamp per dataset.

    Both the local refresh task and GitHub Actions commit the sidecar. A
    textual JSON merge conflicts even when they updated different datasets,
    so the repository's custom git merge driver uses this semantic merge.
    """
    datasets: Dict[str, str] = {}
    latest_updated = None
    latest_updated_ts = None
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        entries = payload.get('datasets')
        if isinstance(entries, dict):
            for name, ts in entries.items():
                parsed = _parse_timestamp(ts)
                if parsed is None:
                    continue
                key = str(name)
                current = datasets.get(key)
                if current is None or parsed > _parse_timestamp(current):
                    datasets[key] = str(ts)
        updated = payload.get('updated_at')
        parsed_updated = _parse_timestamp(updated)
        if parsed_updated is not None and (
            latest_updated_ts is None or parsed_updated > latest_updated_ts
        ):
            latest_updated = str(updated)
            latest_updated_ts = parsed_updated

    if latest_updated is None and datasets:
        latest_updated = max(
            datasets.values(), key=lambda value: _parse_timestamp(value)
        )
    if latest_updated is None:
        latest_updated = (
            pd.Timestamp.now(tz='UTC').isoformat().replace('+00:00', 'Z')
        )
    return {
        'version': 1,
        'updated_at': latest_updated,
        'datasets': dict(sorted(datasets.items())),
    }


def record_snapshots(
    filenames: Iterable[str],
    snapshot_at=None,
    raw_dir: Optional[str] = None,
    metadata_filename: str = METADATA_FILENAME,
) -> Dict[str, str]:
    """Atomically record successful live-refresh timestamps for datasets."""
    raw_dir = _resolve_raw_dir(raw_dir)
    os.makedirs(raw_dir, exist_ok=True)

    entries = load_metadata(raw_dir, metadata_filename)
    ts = _parse_timestamp(snapshot_at) or pd.Timestamp.now(tz='UTC')
    iso = ts.isoformat().replace('+00:00', 'Z')
    for filename in filenames:
        name = os.path.basename(str(filename))
        if name:
            entries[name] = iso

    payload = {
        'version': 1,
        'updated_at': iso,
        'datasets': dict(sorted(entries.items())),
    }
    target = metadata_path(raw_dir, metadata_filename)
    tmp_path = target + '.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write('\n')
    os.replace(tmp_path, target)
    return entries


def get_snapshot_timestamp(
    filename_or_path: str,
    raw_dir: Optional[str] = None,
    metadata_filename: str = METADATA_FILENAME,
) -> Optional[pd.Timestamp]:
    """Return the recorded UTC snapshot timestamp, or None when absent."""
    name = os.path.basename(str(filename_or_path))
    entries = load_metadata(raw_dir, metadata_filename)
    return _parse_timestamp(entries.get(name))


def attach_snapshot_timestamp(
    df: Optional[pd.DataFrame],
    filename_or_path: str,
    raw_dir: Optional[str] = None,
    column: str = 'snapshot_at',
) -> Optional[pd.DataFrame]:
    """Attach the committed snapshot time to a dataframe when available."""
    if df is None or getattr(df, 'empty', False):
        return df
    ts = get_snapshot_timestamp(filename_or_path, raw_dir=raw_dir)
    if ts is not None:
        df[column] = ts
    return df
