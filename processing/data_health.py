"""Data-health observability and fail-closed alert kill switch.

This module is safety/observability only. It never changes projections, gate
thresholds, publication rules, or the ledger schema. The kill switch stops
alert dispatch when odds or data quality is too degraded to trust.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Cache age warnings (hours). The statistical snapshots mirror the 72h
# freshness gate in FeatureEngineer; injuries/lineups/odds change faster.
CACHE_MAX_AGE_HOURS = {
    'espn_recent_games.csv': 72.0,
    'nba_api_advanced.csv': 72.0,
    'nba_api_players.csv': 72.0,
    'nba_api_game_logs.csv': 72.0,
    'nba_api_four_factors.csv': 72.0,
    'espn_injuries.csv': 36.0,
    'rotowire_lineups.json': 24.0,
    'espn_closing_lines.csv': 168.0,
}

# Fail-closed thresholds for the automatic kill switch.
# Trip when >= half of eligible games are missing odds or marked stale, or
# when even one game failed analysis completely.
KILL_SWITCH_MISSING_ODDS_RATIO = 0.5
KILL_SWITCH_STALE_RATIO = 0.5


def _now_ts(now: Optional[Any] = None) -> float:
    if now is None:
        return datetime.now(timezone.utc).timestamp()
    if hasattr(now, 'timestamp'):
        return float(now.timestamp())
    return float(now)


def measure_cache_health(
    raw_dir: Optional[str] = None,
    now: Optional[Any] = None,
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return existence/age/stale status for tracked cached datasets."""
    if raw_dir is None:
        from config import RAW_DIR
        raw_dir = RAW_DIR
    thresholds = thresholds or CACHE_MAX_AGE_HOURS
    now_ts = _now_ts(now)
    report: Dict[str, Dict[str, Any]] = {}
    for name, max_age in thresholds.items():
        path = os.path.join(raw_dir, name)
        if not os.path.exists(path):
            report[name] = {
                'path': path,
                'exists': False,
                'age_hours': None,
                'threshold_hours': max_age,
                'stale': False,
                'missing': True,
            }
            continue
        snap_ts = None
        try:
            from processing.snapshot_metadata import get_snapshot_timestamp
            snap_ts = get_snapshot_timestamp(name, raw_dir=raw_dir)
        except Exception:
            snap_ts = None
        if snap_ts is None:
            # Checkout resets mtimes, so a missing committed timestamp cannot
            # prove freshness. Fail closed instead of trusting os.path.getmtime.
            report[name] = {
                'path': path,
                'exists': True,
                'age_hours': None,
                'threshold_hours': max_age,
                'stale': True,
                'missing': False,
                'timestamp_missing': True,
            }
            continue
        ref_ts = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        age_hours = max(0.0, (ref_ts - snap_ts).total_seconds() / 3600.0)
        report[name] = {
            'path': path,
            'exists': True,
            'age_hours': round(age_hours, 2),
            'threshold_hours': max_age,
            'stale': age_hours > max_age,
            'missing': False,
            'timestamp_missing': False,
        }
    return report


def log_cache_health(
    raw_dir: Optional[str] = None,
    now: Optional[Any] = None,
    log: Optional[logging.Logger] = None,
) -> Dict[str, Dict[str, Any]]:
    """Log stale/missing cache warnings; never raises to callers."""
    log = log or logger
    try:
        report = measure_cache_health(raw_dir=raw_dir, now=now)
    except Exception as exc:
        log.warning("HEALTH cache check failed: %s", exc)
        return {}
    missing = [name for name, info in report.items() if info['missing']]
    stale = []
    for name, info in report.items():
        if not info['stale']:
            continue
        if info.get('timestamp_missing'):
            stale.append(f"{name} (no recorded snapshot timestamp)")
        else:
            stale.append(
                f"{name} ({info['age_hours']:.1f}h > {info['threshold_hours']:.0f}h)"
            )
    for name in missing:
        log.warning("HEALTH cache missing: %s", name)
    for detail in stale:
        log.warning("HEALTH cache stale: %s", detail)
    log.info(
        "HEALTH cache check: %d/%d present, %d stale, %d missing",
        len(report) - len(missing), len(report), len(stale), len(missing),
    )
    return report


def _analysis_features(analysis: Dict[str, Any]) -> Dict[str, Any]:
    features: Dict[str, Any] = {}
    for market in ('spread', 'over_under'):
        market_features = (analysis.get(market) or {}).get('features') or {}
        if isinstance(market_features, dict):
            features.update(market_features)
    base_features = analysis.get('features') or {}
    if isinstance(base_features, dict):
        for key, value in base_features.items():
            features.setdefault(key, value)
    return features


def _analysis_is_stale(analysis: Dict[str, Any]) -> bool:
    features = _analysis_features(analysis)
    if features.get('dq_stale_data') is True:
        return True
    if features.get('data_freshness') is False:
        return True
    for market in ('spread', 'over_under'):
        market_res = analysis.get(market) or {}
        decision = market_res.get('decision') or {}
        if decision.get('suppressed_reason') == 'SUPPRESSED_STALE_DATA':
            return True
        dq_flags = decision.get('data_quality_flags') or {}
        if isinstance(dq_flags, dict) and dq_flags.get('dq_stale_data') is True:
            return True
    return False


def _analysis_has_odds(analysis: Dict[str, Any]) -> bool:
    odds_data = analysis.get('odds_data') or {}
    if isinstance(odds_data, dict):
        if (odds_data.get('spreads') or odds_data.get('totals')):
            return True
    return False


def evaluate_alert_kill_switch(
    candidate_game_ids: List[str],
    analyses: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate the automatic alert kill switch for a slate.

    Fail-closed rules:
      - any candidate game failed to produce an analysis, or
      - at least half of candidate games have no odds markets, or
      - at least half of candidate games have stale-data flags.

    Returns a report with ``tripped``, ``reasons`` and per-game detail lists.
    """
    total = len(candidate_game_ids)
    missing_analysis_gids: List[str] = []
    missing_odds_gids: List[str] = []
    stale_gids: List[str] = []

    for gid in candidate_game_ids:
        gid_s = str(gid)
        analysis = analyses.get(gid_s)
        if not analysis:
            missing_analysis_gids.append(gid_s)
            continue
        if not _analysis_has_odds(analysis):
            missing_odds_gids.append(gid_s)
        if _analysis_is_stale(analysis):
            stale_gids.append(gid_s)

    missing_odds_ratio = (len(missing_odds_gids) / total) if total else 0.0
    stale_ratio = (len(stale_gids) / total) if total else 0.0

    reasons: List[str] = []
    if missing_analysis_gids:
        reasons.append(
            f"analysis_failed: {len(missing_analysis_gids)}/{total} games"
        )
    if total and (missing_odds_ratio >= KILL_SWITCH_MISSING_ODDS_RATIO):
        reasons.append(
            f"odds_missing: {len(missing_odds_gids)}/{total} games "
            f"(threshold >= {KILL_SWITCH_MISSING_ODDS_RATIO:.0%})"
        )
    if total and (stale_ratio >= KILL_SWITCH_STALE_RATIO):
        reasons.append(
            f"stale_data: {len(stale_gids)}/{total} games "
            f"(threshold >= {KILL_SWITCH_STALE_RATIO:.0%})"
        )

    return {
        'tripped': bool(reasons),
        'reasons': reasons,
        'total_games': total,
        'missing_analysis_gids': missing_analysis_gids,
        'missing_odds_gids': missing_odds_gids,
        'stale_gids': stale_gids,
        'metrics': {
            'missing_analysis_count': len(missing_analysis_gids),
            'missing_odds_count': len(missing_odds_gids),
            'stale_count': len(stale_gids),
            'missing_odds_ratio': round(missing_odds_ratio, 3),
            'stale_ratio': round(stale_ratio, 3),
        },
    }
