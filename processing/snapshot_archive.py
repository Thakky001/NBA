"""Daily lookahead-safe snapshots of lineup/injury/roster inputs.

The replay backtest reconstructs historical features as-of game date for game
logs, but roster ratings, injuries and confirmed lineups are still loaded from
the *current* files. Archiving those files every day lets a future replay use
the data that was actually available on that date instead of future knowledge.

Snapshots are best-effort: a failed copy must never break an alert cycle.
"""

import logging
import os
import shutil
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional

from config import DATA_DIR, RAW_DIR

logger = logging.getLogger(__name__)

SNAPSHOT_ROOT = os.path.join(DATA_DIR, 'snapshots')

# Files whose contents are lookahead-prone when replayed later.
SNAPSHOT_FILES = (
    'espn_injuries.csv',
    'rotowire_lineups.json',
    'nba_api_players.csv',
)


def _as_date_str(as_of: Any = None) -> str:
    """Normalize a date-like value to YYYY-MM-DD."""
    if as_of is None:
        return datetime.now().strftime('%Y-%m-%d')
    if hasattr(as_of, 'strftime'):
        return as_of.strftime('%Y-%m-%d')
    return str(as_of)[:10]


def snapshot_dir(as_of: Any = None, root: Optional[str] = None) -> str:
    """Return the snapshot directory path for a given date."""
    return os.path.join(root or SNAPSHOT_ROOT, _as_date_str(as_of))


def archive_daily_snapshot(
    as_of: Any = None,
    raw_dir: Optional[str] = None,
    root: Optional[str] = None,
) -> Dict[str, str]:
    """Copy lookahead-prone inputs into snapshots/<YYYY-MM-DD>/.

    Args:
        as_of: Date of the snapshot (defaults to today).
        raw_dir: Source directory (defaults to config.RAW_DIR).
        root: Snapshot root (defaults to data/snapshots).

    Returns:
        Mapping of archived filename -> destination path. Empty on failure.
    """
    dest_dir = snapshot_dir(as_of, root)
    src_dir = raw_dir or RAW_DIR
    archived: Dict[str, str] = {}

    try:
        os.makedirs(dest_dir, exist_ok=True)
    except Exception as exc:
        logger.warning(f"Could not create snapshot directory {dest_dir}: {exc}")
        return archived

    for filename in SNAPSHOT_FILES:
        src = os.path.join(src_dir, filename)
        if not os.path.exists(src):
            continue
        dst = os.path.join(dest_dir, filename)
        try:
            shutil.copy2(src, dst)
            archived[filename] = dst
        except Exception as exc:
            logger.warning(f"Could not archive {filename} to {dest_dir}: {exc}")

    if archived:
        logger.info(f"Archived {len(archived)} daily snapshot file(s) to {dest_dir}")
    return archived


def has_snapshot(as_of: Any = None, root: Optional[str] = None) -> bool:
    """Return True only when every required snapshot file exists for the date.

    Kept as an alias of :func:`has_complete_snapshot`; the old ``any()``
    behaviour treated a one-file partial snapshot as usable and silently
    weakened replay coverage.
    """
    return has_complete_snapshot(as_of, root)


def snapshot_file_status(as_of: Any = None, root: Optional[str] = None) -> Dict[str, bool]:
    """Return per-file presence for one date's snapshot."""
    directory = snapshot_dir(as_of, root)
    return {f: os.path.exists(os.path.join(directory, f)) for f in SNAPSHOT_FILES}


def snapshot_files_present(as_of: Any = None, root: Optional[str] = None) -> List[str]:
    """Return the archived filenames present for one date."""
    return [f for f, exists in snapshot_file_status(as_of, root).items() if exists]


def has_complete_snapshot(as_of: Any = None, root: Optional[str] = None) -> bool:
    """Return True only when every required snapshot file exists for the date."""
    return all(snapshot_file_status(as_of, root).values())


def snapshot_coverage(dates: Iterable[Any], root: Optional[str] = None) -> Dict[str, Any]:
    """Summarize snapshot availability for replayed dates.

    ``dates_with_snapshot`` keeps the legacy "at least one file" meaning.
    ``dates_with_complete_snapshot`` is the stricter per-file measure, and
    ``missing_files_by_date`` shows exactly what was absent.
    """
    unique = sorted({_as_date_str(d) for d in dates if d is not None})
    covered = []
    complete = []
    missing_files_by_date: Dict[str, List[str]] = {}
    per_file_counts = {f: 0 for f in SNAPSHOT_FILES}

    for d in unique:
        status = snapshot_file_status(d, root)
        present = [f for f, exists in status.items() if exists]
        missing = [f for f, exists in status.items() if not exists]
        if present:
            covered.append(d)
        if not missing:
            complete.append(d)
        else:
            missing_files_by_date[d] = missing
        for f in present:
            per_file_counts[f] += 1

    return {
        'dates_replayed': len(unique),
        'dates_with_snapshot': len(covered),
        'covered_dates': covered,
        'dates_with_complete_snapshot': len(complete),
        'complete_dates': complete,
        'per_file_counts': per_file_counts,
        'missing_files_by_date': missing_files_by_date,
    }
