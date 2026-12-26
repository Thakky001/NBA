"""Prediction Ledger & Performance Tracking Module.

Provides functions to record pre-game predictions, automatically grade finished
games against actual scores, compute win rates, ROI, and breakdown metrics,
and backfill historical records.
"""

import os
import json
import logging
from typing import Dict, List, Optional, Any, Tuple, Union
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np

from config import RAW_DIR, normalize_team_name, calculate_home_spread
from analysis.publication import resolve_analysis, resolve_row, ou_publish_mode

logger = logging.getLogger('prediction_tracker')

LEDGER_PATH = os.path.join(RAW_DIR, 'predictions_ledger.csv')
THAI_TZ = timezone(timedelta(hours=7))

#: Bumped whenever the projection changes enough that rows from before and
#: after are not the same model. The ledger stores it on every row and the
#: residual history only reads rows that match, so a bump both marks the
#: cut-over and refuses to train on the previous scale.
#: v3: one 70/30 rating formula for every team, RotoWire lineup removed.
#: v4: P0 data-correctness fixes (US-slate rest days, current-season splits/H2H,
#:     SDV home/away merge, advanced/player freshness gate). Rest adjustment
#:     changed enough projections to cut over instead of pooling with v3.
MODEL_VERSION = "nba-baseline-v4"

#: `*_win_prob` is the probability of the pick side (0.5 when NEUTRAL).
#: `*_model_prob` is the unmasked canonical probability: P(HOME covers) for the
#: spread and P(OVER) for the total, so NEUTRAL decisions stay auditable.
LEDGER_COLUMNS = [
    'game_id',
    'date',
    'home_team',
    'away_team',
    'spread_line',
    'total_line',
    'ou_recommendation',
    'ou_edge',
    'ou_win_prob',
    'ou_model_prob',
    'ou_verdict',
    'sp_recommendation',
    'sp_cover_edge',
    'sp_win_prob',
    'sp_model_prob',
    'sp_verdict',
    'home_score',
    'away_score',
    'actual_total',
    'actual_margin',
    'ou_result',
    'sp_result',
    'verdict_result',
    'status',
    'forecast_as_of',
    'model_version',
    'features_snapshot',
    'projected_margin',
    'projected_total',
    'spread_odds',
    'total_odds',
    'odds_provider',
    # Phase 2.2 Schema Extensions (Game-Level Prefix)
    'sp_pick_side',
    'sp_pick_prob',
    'sp_anchor_line',
    'sp_current_line',
    'sp_edge_vs_open',
    'sp_edge_vs_current',
    'sp_is_actionable',
    'sp_suppressed_reason',
    'ou_pick_side',
    'ou_pick_prob',
    'ou_anchor_line',
    'ou_current_line',
    'ou_edge_vs_open',
    'ou_edge_vs_current',
    'ou_is_actionable',
    'ou_suppressed_reason',
    'gate_version',
    'data_quality_flags',
    # Publication layer (what users actually received)
    'sp_clash_flag',
    'sp_model_is_actionable',
    'sp_is_published',
    'sp_publish_reason',
    'sp_published_recommendation',
    'sp_published_result',
    'ou_clash_flag',
    'ou_model_is_actionable',
    'ou_is_published',
    'ou_publish_reason',
    'ou_published_recommendation',
    'ou_published_result',
    'published_at',
    'record_source',
    # Audit timestamps. Blank on legacy rows that predate the columns.
    'result_available_at',
    'graded_at'
]


PUBLISHED_COLUMNS = [
    'sp_clash_flag',
    'sp_model_is_actionable', 'sp_is_published', 'sp_is_actionable',
    'sp_publish_reason', 'sp_published_recommendation', 'sp_published_result',
    'ou_clash_flag',
    'ou_model_is_actionable', 'ou_is_published', 'ou_is_actionable',
    'ou_publish_reason', 'ou_published_recommendation', 'ou_published_result',
    'published_at', 'record_source'
]

BOOL_COLUMNS = [
    'sp_clash_flag', 'sp_model_is_actionable', 'sp_is_published',
    'ou_clash_flag', 'ou_model_is_actionable', 'ou_is_published'
]


STRING_COLUMNS = [
    'game_id', 'date', 'home_team', 'away_team',
    'ou_recommendation', 'ou_verdict', 'sp_recommendation', 'sp_verdict',
    'ou_result', 'sp_result', 'verdict_result', 'status',
    'spread_odds', 'total_odds', 'odds_provider',
    'sp_pick_side', 'sp_suppressed_reason', 'ou_pick_side', 'ou_suppressed_reason',
    'gate_version', 'data_quality_flags',
    'sp_publish_reason', 'sp_published_recommendation', 'sp_published_result',
    'ou_publish_reason', 'ou_published_recommendation', 'ou_published_result',
    'published_at', 'record_source',
    'result_available_at', 'graded_at'
]


def load_ledger() -> pd.DataFrame:
    """Load existing predictions ledger or return empty DataFrame with schema."""
    if os.path.exists(LEDGER_PATH):
        try:
            df = pd.read_csv(LEDGER_PATH, dtype={'game_id': str})
            # Ensure all expected columns exist
            for col in LEDGER_COLUMNS:
                if col not in df.columns:
                    df[col] = None
            for col in STRING_COLUMNS:
                if col in df.columns:
                    df[col] = df[col].astype(object)

            # Auto-prune any accidental future PENDING predictions from earlier bugs
            now_thai_str = datetime.now(THAI_TZ).strftime('%Y-%m-%d')
            future_pending = (df['date'].astype(str) > now_thai_str) & (df['status'] == 'PENDING')
            if future_pending.any():
                logger.info(f"Purging {future_pending.sum()} premature future pending prediction(s) from ledger.")
                df = df[~future_pending].reset_index(drop=True)
                save_ledger(df)

            return df
        except Exception as exc:
            logger.warning(f"Error reading {LEDGER_PATH}: {exc}; returning empty ledger.")
    df = pd.DataFrame(columns=LEDGER_COLUMNS)
    for col in STRING_COLUMNS:
        df[col] = df[col].astype(object)
    return df


def save_ledger(df: pd.DataFrame) -> bool:
    """Save predictions ledger to disk safely.

    Returns True when the file was written. Callers that publish picks must
    check this: a silent write failure used to mark games as alerted while the
    ledger row was lost for good.
    """
    try:
        os.makedirs(os.path.dirname(LEDGER_PATH), exist_ok=True)
        # Reorder columns to standard schema
        cols = [c for c in LEDGER_COLUMNS if c in df.columns]
        df[cols].to_csv(LEDGER_PATH, index=False, encoding='utf-8')
        return True
    except Exception as exc:
        logger.error(f"Failed to save predictions ledger to {LEDGER_PATH}: {exc}")
        return False


def _is_blank(value: Any) -> bool:
    """True for None / NaN / empty-string values."""
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() in ('', 'nan', 'none', 'nat')


def _as_bool(value: Any, default: bool = False) -> bool:
    """Coerce CSV round-tripped booleans to bool."""
    if isinstance(value, bool):
        return value
    if _is_blank(value):
        return default
    text = str(value).strip().lower()
    if text in ('true', '1', '1.0', 'yes'):
        return True
    if text in ('false', '0', '0.0', 'no'):
        return False
    return default


def _row_gate(row: Any, prefix: str) -> Dict[str, Any]:
    """Read stored publication fields, deriving them only when absent.

    A stored ``PASS`` is a legacy suppression marker (the pick was blocked only
    because the market clashed). Policy B treats those as real picks, so they
    are re-resolved from the raw recommendation instead of staying PASS.
    """
    stored_rec = row.get(f'{prefix}_published_recommendation')
    if not _is_blank(stored_rec) and str(stored_rec).strip().upper() != 'PASS':
        stored_clash = row.get(f'{prefix}_clash_flag')
        if _is_blank(stored_clash):
            derived = resolve_row(row, prefix)
            clash = bool(derived.get('clash'))
        else:
            clash = _as_bool(stored_clash)
        return {
            'is_published': _as_bool(row.get(f'{prefix}_is_published')),
            'published_recommendation': str(stored_rec),
            'publish_reason': None if _is_blank(row.get(f'{prefix}_publish_reason')) else str(row.get(f'{prefix}_publish_reason')),
            'clash': clash,
        }
    return resolve_row(row, prefix)


def ensure_published_columns(df: pd.DataFrame, derive: bool = True) -> pd.DataFrame:
    """Return a ledger copy with publication columns populated.

    Missing columns are added. When ``derive`` is True, missing/legacy-PASS
    publication fields are resolved under Policy B (every STRONG/LEAN pick is
    published; a clash is a warning), and published results are graded from the
    final score. Raw columns are never modified.
    """
    if df is None:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    out = df.copy()
    for col in LEDGER_COLUMNS:
        if col not in out.columns:
            out[col] = None
    if not derive:
        return out

    for idx, row in out.iterrows():
        status = str(row.get('status', '')).upper()
        for prefix in ('sp', 'ou'):
            gate = _row_gate(row, prefix)
            model_act_raw = row.get(f'{prefix}_model_is_actionable')
            if _is_blank(model_act_raw):
                model_act = _as_bool(row.get(f'{prefix}_is_actionable'), gate['is_published'])
            else:
                model_act = _as_bool(model_act_raw)
            effective_act = bool(model_act) and bool(gate['is_published'])

            out.at[idx, f'{prefix}_clash_flag'] = bool(gate.get('clash', False))
            out.at[idx, f'{prefix}_is_published'] = bool(gate['is_published'])
            out.at[idx, f'{prefix}_published_recommendation'] = gate['published_recommendation']
            out.at[idx, f'{prefix}_publish_reason'] = gate['publish_reason']
            out.at[idx, f'{prefix}_model_is_actionable'] = bool(model_act)
            out.at[idx, f'{prefix}_is_actionable'] = effective_act
            if not effective_act and not gate['is_published'] and not _is_blank(gate['publish_reason']):
                if _is_blank(row.get(f'{prefix}_suppressed_reason')):
                    out.at[idx, f'{prefix}_suppressed_reason'] = gate['publish_reason']

            if status == 'GRADED':
                needs_result = _is_blank(row.get(f'{prefix}_published_result'))
                # Legacy PASS rows carry a stale SKIPPED; regrade now published.
                if not needs_result and gate['is_published'] and str(row.get(f'{prefix}_published_result')).strip().upper() == 'SKIPPED':
                    needs_result = True
                if needs_result:
                    if gate['is_published']:
                        if prefix == 'sp':
                            out.at[idx, 'sp_published_result'] = grade_spread_pick(
                                gate['published_recommendation'],
                                row.get('spread_line'),
                                row.get('actual_margin')
                            )
                        else:
                            out.at[idx, 'ou_published_result'] = grade_over_under_pick(
                                gate['published_recommendation'],
                                row.get('total_line'),
                                row.get('actual_total')
                            )
                    else:
                        out.at[idx, f'{prefix}_published_result'] = 'SKIPPED'
    return out



def get_historical_residuals(
    as_of: Optional[str] = None
) -> Tuple[Optional[List[float]], Optional[List[float]]]:
    """Extract historical margin and total residuals from graded ledger predictions."""
    prior = load_ledger()
    margin_residuals, total_residuals = [], []
    if not prior.empty and {'forecast_as_of', 'model_version', 'status', 'actual_margin', 'actual_total', 'projected_margin', 'projected_total'}.issubset(prior.columns):
        prior_df = prior.copy()
        prior_df['forecast_as_of'] = pd.to_datetime(prior_df['forecast_as_of'], utc=True, errors='coerce')
        if as_of:
            cutoff = pd.Timestamp(as_of)
            cutoff = cutoff.tz_localize('UTC') if cutoff.tzinfo is None else cutoff.tz_convert('UTC')
        else:
            cutoff = pd.Timestamp.now(timezone.utc)

        # Walk-forward safety: a row may be forecast before the cutoff but only
        # resolved afterwards (game still in progress), which would leak the
        # future into a replay. Prefer the observed ``result_available_at``;
        # legacy rows have no timestamp, so treat the result as known one day
        # after the slate date (conservative end-of-day fallback).
        if 'result_available_at' in prior_df.columns:
            resolved_at = pd.to_datetime(prior_df['result_available_at'], utc=True, errors='coerce')
        else:
            resolved_at = pd.Series(pd.NaT, index=prior_df.index)
        fallback = pd.to_datetime(prior_df['date'], errors='coerce') + pd.Timedelta(days=1)
        resolved_at = resolved_at.fillna(fallback.dt.tz_localize('UTC') if fallback.dt.tz is None else fallback)

        mask = (
            (prior_df['model_version'] == MODEL_VERSION)
            & (prior_df['status'] == 'GRADED')
            & (prior_df['forecast_as_of'] < cutoff)
            & resolved_at.notna()
            & (resolved_at < cutoff)
        )
        eligible = prior_df[mask]
        for _, prior_row in eligible.iterrows():
            if pd.notna(prior_row['actual_margin']) and pd.notna(prior_row['projected_margin']):
                margin_residuals.append(float(prior_row['actual_margin']) - float(prior_row['projected_margin']))
            if pd.notna(prior_row['actual_total']) and pd.notna(prior_row['projected_total']):
                total_residuals.append(float(prior_row['actual_total']) - float(prior_row['projected_total']))
    m_res = margin_residuals if len(margin_residuals) >= 2 else None
    t_res = total_residuals if len(total_residuals) >= 2 else None
    return m_res, t_res


def compute_game_analysis(
    game: Dict[str, Any],
    analyzer: Any,
    espn: Optional[Any] = None,
    odds_coll: Optional[Any] = None,
    forecast_as_of: Optional[str] = None,
    margin_residuals: Optional[List[float]] = None,
    total_residuals: Optional[List[float]] = None
) -> Dict[str, Any]:
    """Compute matchup analysis for a game with consistent odds, lines, and residual inputs.
    
    Ensures identical lines, odds, and residuals are used between pre-game ledger locking
    and alerting cards without divergent duplicate computation.
    """
    raw_home = game.get('home_team', 'Unknown')
    raw_away = game.get('away_team', 'Unknown')
    home = normalize_team_name(raw_home) or raw_home
    away = normalize_team_name(raw_away) or raw_away
    gid = str(game.get('game_id', ''))

    # 1. Keyless ESPN odds (fallback: The Odds API consensus)
    c_spread, c_total = None, None
    spread_odds = total_odds = None
    odds_data = None
    odds_provider = None
    if odds_coll:
        try:
            try:
                odds_data = odds_coll.get_game_odds(home, away, game_id=gid)
            except TypeError:
                odds_data = odds_coll.get_game_odds(home, away)
            c_spread, c_total = odds_coll.get_consensus_lines(odds_data)
            if odds_data:
                odds_provider = odds_data.get('provider')
                if not odds_provider and (odds_data.get('spreads') or odds_data.get('totals')):
                    odds_provider = 'The Odds API (consensus)'
            for book in odds_data.get('spreads', {}).values():
                if book.get('home') == c_spread and book.get('home_price') is not None and book.get('away_price') is not None:
                    spread_odds = [book['home_price'], book['away_price']]
                    break
            for book in odds_data.get('totals', {}).values():
                if book.get('over') == c_total and book.get('over_price') is not None and book.get('under_price') is not None:
                    total_odds = [book['over_price'], book['under_price']]
                    break
        except Exception:
            pass

    if odds_coll is not None and (
        not odds_data
        or not (odds_data.get('spreads') or odds_data.get('totals'))
    ):
        logger.warning(
            "HEALTH odds empty for %s @ %s (game_id=%s); "
            "falling back to scoreboard/pickcenter lines",
            away, home, gid or 'unknown',
        )

    # 2. Scoreboard lines
    raw_spread = game.get('spread')
    raw_ou = game.get('over_under')
    sp_val = calculate_home_spread(raw_spread, home, away)
    ou_val = float(raw_ou) if pd.notna(raw_ou) else None

    if c_spread is not None: sp_val = c_spread
    if c_total is not None: ou_val = c_total

    # 3. ESPN pickcenter line movement fallback
    lm_data = {}
    if espn and hasattr(espn, 'get_game_line_movement'):
        try:
            lm_data = espn.get_game_line_movement(str(gid))
        except Exception:
            pass

    open_total = lm_data.get('open_total')
    open_spread = lm_data.get('open_spread')

    if sp_val is None:
        sp_val = lm_data.get('current_spread') or lm_data.get('open_spread')
    if ou_val is None:
        ou_val = lm_data.get('current_total') or lm_data.get('open_total')

    as_of = forecast_as_of or datetime.now(timezone.utc).isoformat()
    if margin_residuals is None or total_residuals is None:
        hist_m, hist_t = get_historical_residuals(as_of)
        if margin_residuals is None:
            margin_residuals = hist_m
        if total_residuals is None:
            total_residuals = hist_t

    analysis = analyzer.full_matchup_analysis(
        home_team=home,
        away_team=away,
        spread_line=sp_val,
        over_under_line=ou_val,
        open_spread=open_spread,
        open_line=open_total,
        game_date=as_of,
        spread_odds=spread_odds,
        total_odds=total_odds,
        margin_residuals=margin_residuals,
        total_residuals=total_residuals
    )
    analysis['resolved_context'] = {
        'game_id': gid,
        'home_team': home,
        'away_team': away,
        'spread_line': sp_val,
        'total_line': ou_val,
        'open_spread': open_spread,
        'open_total': open_total,
        'spread_odds': spread_odds,
        'total_odds': total_odds,
        'odds_provider': odds_provider,
        'forecast_as_of': as_of
    }
    analysis['odds_data'] = odds_data
    return analysis


def record_slate_predictions(
    date_str: str,
    scoreboard_df: pd.DataFrame,
    analyzer: Any,
    espn: Optional[Any] = None,
    odds_coll: Optional[Any] = None,
    max_minutes_before: Optional[float] = 60.0,
    force: bool = False,
    precomputed_analyses: Optional[Dict[str, Dict[str, Any]]] = None,
    return_analyses: bool = False,
    only_game_ids: Optional[Any] = None,
    record_source: str = 'alert',
    published_at: Optional[str] = None
) -> Union[int, Tuple[int, Dict[str, Dict[str, Any]]]]:
    """Record pre-game predictions for games in the slate within the pre-game window.

    Locks in official pre-game predictions and closing lines before tip-off.
    Never records future dates or games already in progress/finished.

    Args:
        date_str: Date string ('YYYY-MM-DD').
        scoreboard_df: ESPN scoreboard DataFrame.
        analyzer: Matchup TrendAnalyzer.
        espn: ESPN collector instance.
        odds_coll: Odds collector instance.
        max_minutes_before: Only record games within N minutes before tip-off (default: 60 min).
            If None, records all scheduled games for today regardless of tip-off time.
        force: If True, bypass timing filters (used in tests or offline grading).
        precomputed_analyses: Optional mapping of game_id -> pre-computed analysis dict.
        return_analyses: If True, return (count, analyses_dict).
        only_game_ids: Optional iterable of game ids that were actually published.
            When provided the tip-off window guard is skipped (selection is done
            by the caller) but future/completed games are still rejected.
        record_source: Who wrote the row ('alert' is the only production writer).
        published_at: UTC timestamp of the successful alert send.

    Returns:
        int or (int, dict): Number of new predictions recorded (and analyses dict if return_analyses=True).
    """
    if scoreboard_df is None or scoreboard_df.empty:
        return (0, {}) if return_analyses else 0

    allowed_gids = None
    if only_game_ids is not None:
        allowed_gids = {str(g).strip() for g in only_game_ids}

    now_thai = datetime.now(THAI_TZ)
    today_thai_str = now_thai.strftime('%Y-%m-%d')

    # Guard 1: Never record future dates (games on future dates are preview-only)
    if not force and date_str > today_thai_str:
        logger.info(
            f"Bypassing prediction recording for future date {date_str} (today is {today_thai_str}). "
            f"Pre-game predictions will lock on game day within the pre-game window."
        )
        return (0, {}) if return_analyses else 0

    ledger_df = load_ledger()
    existing_gids = set(ledger_df['game_id'].astype(str).tolist()) if not ledger_df.empty else set()

    new_rows = []
    analyses_by_gid = {}

    for _, game in scoreboard_df.iterrows():
        gid = str(game.get('game_id', '')).strip()
        if not gid:
            continue
        if allowed_gids is not None and gid not in allowed_gids:
            continue

        # Fast bypass: if already recorded in ledger and caller didn't ask for analyses, skip immediately
        if not return_analyses and gid in existing_gids:
            continue

        status_str = str(game.get('status', '')).upper()

        # Guard 2: Skip games already in progress or completed
        # Predictions MUST be locked in PRE-GAME, never retroactively during or after the match!
        if not force and any(s in status_str for s in ['FINAL', 'PROGRESS', 'LIVE', 'HALFTIME']):
            continue

        # Guard 3: Check tip-off time window (only record if within max_minutes_before, e.g. 60m)
        if not force and max_minutes_before is not None and allowed_gids is None:
            thai_dt = game.get('thai_datetime')
            if thai_dt is not None and not pd.isna(thai_dt):
                if isinstance(thai_dt, pd.Timestamp):
                    game_time = thai_dt.to_pydatetime()
                elif isinstance(thai_dt, str):
                    try:
                        game_time = pd.to_datetime(thai_dt).to_pydatetime()
                    except Exception:
                        game_time = None
                else:
                    game_time = thai_dt

                if game_time is not None:
                    if game_time.tzinfo is None:
                        game_time = game_time.replace(tzinfo=THAI_TZ)

                    minutes_until = (game_time - now_thai).total_seconds() / 60.0

                    # Defer recording if game is too far in the future (e.g. > 60 mins away)
                    if minutes_until > max_minutes_before:
                        continue
                    # Skip if game already tipped off
                    if minutes_until < -5.0:
                        continue

        # Run or reuse analysis
        try:
            if precomputed_analyses and gid in precomputed_analyses:
                analysis = precomputed_analyses[gid]
            else:
                g_dict = game.to_dict() if isinstance(game, pd.Series) else dict(game)
                analysis = compute_game_analysis(
                    game=g_dict,
                    analyzer=analyzer,
                    espn=espn,
                    odds_coll=odds_coll
                )
            analyses_by_gid[gid] = analysis
        except Exception as exc:
            logger.warning(f"Error analyzing game {gid}: {exc}")
            continue

        if gid in existing_gids:
            continue

        ctx = analysis.get('resolved_context') or {}
        home = ctx.get('home_team') or normalize_team_name(game.get('home_team', '')) or game.get('home_team', '')
        away = ctx.get('away_team') or normalize_team_name(game.get('away_team', '')) or game.get('away_team', '')
        sp_val = ctx.get('spread_line')
        ou_val = ctx.get('total_line')
        spread_odds = ctx.get('spread_odds')
        total_odds = ctx.get('total_odds')
        odds_provider = ctx.get('odds_provider')
        forecast_as_of = ctx.get('forecast_as_of') or datetime.now(timezone.utc).isoformat()

        ou_res = analysis.get('over_under') or {}
        sp_res = analysis.get('spread') or {}

        ou_decision = ou_res.get('decision') or {}
        sp_decision = sp_res.get('decision') or {}

        ou_lm = ou_res.get('line_movement') or {}
        sp_lm = sp_res.get('line_movement') or {}

        eff_ou_rec = ou_res.get('recommendation', 'NEUTRAL')
        eff_sp_rec = sp_res.get('recommendation', 'NEUTRAL')
        # New alerts follow the O/U policy (default: STRONG only, LEAN shadow).
        # Backfill stays Policy B so historical research rows keep their meaning.
        ou_mode = ou_publish_mode() if record_source == 'alert' else 'all'
        publication = resolve_analysis(analysis, ou_mode=ou_mode)

        sp_model_actionable = bool(sp_decision.get('is_actionable', eff_sp_rec != 'NEUTRAL'))
        ou_model_actionable = bool(ou_decision.get('is_actionable', eff_ou_rec != 'NEUTRAL'))
        sp_gate = publication['spread']
        ou_gate = publication['over_under']
        sp_suppressed = sp_decision.get('suppressed_reason')
        ou_suppressed = ou_decision.get('suppressed_reason')
        if not sp_gate['is_published'] and sp_gate['publish_reason']:
            sp_suppressed = sp_suppressed or sp_gate['publish_reason']
        if not ou_gate['is_published'] and ou_gate['publish_reason']:
            ou_suppressed = ou_suppressed or ou_gate['publish_reason']

        dq_summary = {
            k: v for k, v in analysis.get('features', {}).items() if str(k).startswith('dq_')
        }

        new_rows.append({
            'game_id': gid,
            'date': date_str,
            'home_team': home,
            'away_team': away,
            'spread_line': sp_val,
            'total_line': ou_val,
            'ou_recommendation': eff_ou_rec,
            'ou_edge': round(ou_res.get('total_edge', 0.0), 2) if ou_res.get('total_edge') is not None else None,
            'ou_win_prob': round(ou_res.get('win_prob', 0.5), 4) if ou_res.get('win_prob') is not None else None,
            'ou_model_prob': round(ou_res['model_prob'], 4) if ou_res.get('model_prob') is not None else None,
            'ou_verdict': ou_lm.get('verdict'),
            'sp_recommendation': eff_sp_rec,
            'sp_cover_edge': round(sp_res.get('cover_edge', 0.0), 2) if sp_res.get('cover_edge') is not None else None,
            'sp_win_prob': round(sp_res.get('win_prob', 0.5), 4) if sp_res.get('win_prob') is not None else None,
            'sp_model_prob': round(sp_res['model_prob'], 4) if sp_res.get('model_prob') is not None else None,
            'sp_verdict': sp_lm.get('verdict'),
            'home_score': None,
            'away_score': None,
            'actual_total': None,
            'actual_margin': None,
            'ou_result': None,
            'sp_result': None,
            'verdict_result': None,
            'status': 'PENDING',
            'forecast_as_of': forecast_as_of,
            'model_version': MODEL_VERSION,
            'features_snapshot': json.dumps(analysis.get('features', {}), default=str, sort_keys=True),
            'projected_margin': sp_res.get('projected_margin'),
            'projected_total': ou_res.get('projected_total'),
            'spread_odds': json.dumps(spread_odds),
            'total_odds': json.dumps(total_odds),
            'odds_provider': odds_provider,
            # Phase 2.2 Schema Extensions (Game-Level Prefix)
            'sp_pick_side': sp_decision.get('pick_side'),
            'sp_pick_prob': sp_decision.get('pick_prob'),
            'sp_anchor_line': sp_decision.get('anchor_line') or sp_val,
            'sp_current_line': sp_val,
            'sp_edge_vs_open': sp_decision.get('edge_vs_open'),
            'sp_edge_vs_current': sp_decision.get('edge_vs_current') if sp_decision.get('edge_vs_current') is not None else sp_res.get('cover_edge'),
            'sp_is_actionable': bool(sp_model_actionable and sp_gate['is_published']),
            'sp_suppressed_reason': sp_suppressed,
            'ou_pick_side': ou_decision.get('pick_side'),
            'ou_pick_prob': ou_decision.get('pick_prob'),
            'ou_anchor_line': ou_decision.get('anchor_line') or ou_val,
            'ou_current_line': ou_val,
            'ou_edge_vs_open': ou_decision.get('edge_vs_open'),
            'ou_edge_vs_current': ou_decision.get('edge_vs_current') if ou_decision.get('edge_vs_current') is not None else ou_res.get('total_edge'),
            'ou_is_actionable': bool(ou_model_actionable and ou_gate['is_published']),
            'ou_suppressed_reason': ou_suppressed,
            'gate_version': sp_decision.get('gate_version') or ou_decision.get('gate_version') or 'gate-v2.1',
            'data_quality_flags': json.dumps(dq_summary),
            # Publication layer fields
            'sp_clash_flag': bool(sp_gate.get('clash')),
            'sp_model_is_actionable': sp_model_actionable,
            'sp_is_published': bool(sp_gate['is_published']),
            'sp_publish_reason': sp_gate['publish_reason'],
            'sp_published_recommendation': sp_gate['published_recommendation'],
            'sp_published_result': None,
            'ou_clash_flag': bool(ou_gate.get('clash')),
            'ou_model_is_actionable': ou_model_actionable,
            'ou_is_published': bool(ou_gate['is_published']),
            'ou_publish_reason': ou_gate['publish_reason'],
            'ou_published_recommendation': ou_gate['published_recommendation'],
            'ou_published_result': None,
            'published_at': published_at,
            'record_source': record_source,
            'result_available_at': None,
            'graded_at': None
        })
        existing_gids.add(gid)

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        ledger_df = pd.concat([ledger_df, new_df], ignore_index=True)
        if not save_ledger(ledger_df):
            raise RuntimeError(
                f"Failed to persist {len(new_rows)} prediction(s) to {LEDGER_PATH}"
            )
        logger.info(f"Recorded {len(new_rows)} new predictions to ledger.")

    return (len(new_rows), analyses_by_gid) if return_analyses else len(new_rows)


def grade_finished_games(scoreboard_df: pd.DataFrame) -> int:
    """Grade pending predictions against final scores.

    Matches game_id with completed games (STATUS_FINAL) in scoreboard_df,
    computes actual total & margin, and evaluates WIN / LOSS / PUSH.
    Records when the final score was first observed (``result_available_at``)
    and when the row was last graded (``graded_at``) for audit purposes.

    Returns:
        int: Number of newly graded predictions.
    """
    if scoreboard_df is None or scoreboard_df.empty:
        return 0

    ledger_df = load_ledger()
    if ledger_df.empty:
        return 0

    # Build map of final games
    final_games = {}
    for _, game in scoreboard_df.iterrows():
        st_raw = str(game.get('status', '')).upper()
        if 'FINAL' in st_raw:
            gid = str(game.get('game_id', '')).strip()
            h_score = game.get('home_score')
            a_score = game.get('away_score')
            if pd.notna(h_score) and pd.notna(a_score) and str(h_score).strip() != '' and str(a_score).strip() != '':
                try:
                    final_games[gid] = (float(h_score), float(a_score))
                except (ValueError, TypeError):
                    pass

    if not final_games:
        return 0

    for col in ['ou_result', 'sp_result', 'verdict_result', 'status',
                'sp_published_result', 'ou_published_result',
                'sp_published_recommendation', 'ou_published_recommendation',
                'sp_publish_reason', 'ou_publish_reason',
                'published_at', 'record_source']:
        if col in ledger_df.columns:
            ledger_df[col] = ledger_df[col].astype(object)

    core_pub_cols = [
        'sp_clash_flag', 'sp_is_published', 'sp_published_recommendation',
        'ou_clash_flag', 'ou_is_published', 'ou_published_recommendation',
        'sp_published_result', 'ou_published_result'
    ]
    graded_rows = ledger_df[ledger_df['status'] == 'GRADED'] if 'status' in ledger_df.columns else ledger_df.iloc[0:0]
    missing_publication = any(
        col not in ledger_df.columns or graded_rows[col].isna().any()
        for col in core_pub_cols
    )

    graded_count = 0
    grade_ts = datetime.now(timezone.utc).isoformat()
    for idx, row in ledger_df.iterrows():
        gid = str(row['game_id'])
        if gid in final_games and (row['status'] != 'GRADED' or pd.isna(row['ou_result'])):
            h_pts, a_pts = final_games[gid]
            act_total = h_pts + a_pts
            act_margin = h_pts - a_pts  # Home - Away

            t_line = row['total_line']
            s_line = row['spread_line']

            ou_res = grade_over_under_pick(row['ou_recommendation'], t_line, act_total)
            sp_res = grade_spread_pick(row['sp_recommendation'], s_line, act_margin)
            v_res = grade_verdict_pick(row['ou_verdict'], row['ou_recommendation'], t_line, act_total)

            # Published picks grading
            sp_gate = _row_gate(row, 'sp')
            ou_gate = _row_gate(row, 'ou')

            if sp_gate['is_published']:
                sp_pub_res = grade_spread_pick(sp_gate['published_recommendation'], s_line, act_margin)
            else:
                sp_pub_res = 'SKIPPED'

            if ou_gate['is_published']:
                ou_pub_res = grade_over_under_pick(ou_gate['published_recommendation'], t_line, act_total)
            else:
                ou_pub_res = 'SKIPPED'

            ledger_df.at[idx, 'home_score'] = h_pts
            ledger_df.at[idx, 'away_score'] = a_pts
            ledger_df.at[idx, 'actual_total'] = act_total
            ledger_df.at[idx, 'actual_margin'] = act_margin
            ledger_df.at[idx, 'ou_result'] = ou_res
            ledger_df.at[idx, 'sp_result'] = sp_res
            ledger_df.at[idx, 'verdict_result'] = v_res
            ledger_df.at[idx, 'sp_published_result'] = sp_pub_res
            ledger_df.at[idx, 'ou_published_result'] = ou_pub_res
            ledger_df.at[idx, 'status'] = 'GRADED'
            if _is_blank(row.get('result_available_at')):
                ledger_df.at[idx, 'result_available_at'] = grade_ts
            ledger_df.at[idx, 'graded_at'] = grade_ts
            graded_count += 1

    if graded_count > 0 or missing_publication:
        ledger_df = ensure_published_columns(ledger_df, derive=True)
        save_ledger(ledger_df)
        if graded_count > 0:
            logger.info(f"Graded {graded_count} finished predictions in ledger.")
        if missing_publication:
            logger.info("Filled publication columns for existing ledger rows.")

    return graded_count


def grade_over_under_pick(recommendation: Any, total_line: Any, actual_total: float) -> str:
    """Evaluate Over/Under pick outcome."""
    if pd.isna(recommendation) or pd.isna(total_line) or actual_total is None:
        return 'SKIPPED'
    try:
        line = float(total_line)
    except (ValueError, TypeError):
        return 'SKIPPED'

    rec = str(recommendation).upper()
    if 'OVER' in rec:
        if actual_total > line: return 'WIN'
        elif actual_total < line: return 'LOSS'
        else: return 'PUSH'
    elif 'UNDER' in rec:
        if actual_total < line: return 'WIN'
        elif actual_total > line: return 'LOSS'
        else: return 'PUSH'
    return 'SKIPPED'


def grade_spread_pick(recommendation: Any, spread_line: Any, actual_margin: float) -> str:
    """Evaluate Spread pick outcome (spread_line is relative to home team)."""
    if pd.isna(recommendation) or pd.isna(spread_line) or actual_margin is None:
        return 'SKIPPED'
    try:
        s_val = float(spread_line)
    except (ValueError, TypeError):
        return 'SKIPPED'

    # Home covers if actual_margin + spread_line > 0
    # e.g. Home wins by 5 with -4.5 -> 5 + (-4.5) = +0.5 > 0 -> Home covers
    cover_diff = actual_margin + s_val
    rec = str(recommendation).upper()

    if 'HOME' in rec:
        if cover_diff > 0: return 'WIN'
        elif cover_diff < 0: return 'LOSS'
        else: return 'PUSH'
    elif 'AWAY' in rec:
        if cover_diff < 0: return 'WIN'
        elif cover_diff > 0: return 'LOSS'
        else: return 'PUSH'
    return 'SKIPPED'


def grade_verdict_pick(verdict: Any, recommendation: Any, total_line: Any, actual_total: float) -> str:
    """Evaluate Directional Verdict outcome."""
    if pd.isna(verdict) or verdict in ['NO_DATA', 'PASS', 'CAPITAL_PRESERVATION', 'LIVE_TRACKING', None]:
        return 'SKIPPED'
    v_str = str(verdict).upper()
    if v_str in ['FOLLOW_MODEL', 'CONFIRMED_ALIGNED', 'STABLE_MODEL']:
        return grade_over_under_pick(recommendation, total_line, actual_total)
    return 'SKIPPED'


def _parse_odds_pair(raw: Any) -> Optional[Tuple[float, float]]:
    """Parse a stored ``[side_a, side_b]`` odds pair from JSON or a list."""
    if _is_blank(raw):
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    pair = []
    for value in raw:
        if _is_blank(value):
            return None
        try:
            odds = float(str(value).strip())
        except (TypeError, ValueError):
            return None
        if odds == 0:
            return None
        pair.append(odds)
    return pair[0], pair[1]


def _is_decimal_odds_pair(pair: Tuple[float, float]) -> bool:
    """True for a decimal-odds pair (e.g. 1.91/2.10), False for American."""
    return all(1.0 < abs(v) <= 20.0 for v in pair)


def _odds_profit_per_unit(odds: float, decimal: bool = False) -> Optional[float]:
    """Profit on a 1-unit stake at the given price."""
    if decimal:
        return odds - 1.0 if odds > 1.0 else None
    if odds < 0:
        return 100.0 / abs(odds)
    if odds > 0:
        return odds / 100.0
    return None


def _pick_side_from_row(row: Any, prefix: str, published: bool = False) -> Optional[str]:
    """Read the picked side, falling back to the stored recommendation text."""
    raw_side = row.get(f'{prefix}_pick_side')
    if isinstance(raw_side, str):
        candidate = raw_side.strip().upper()
        valid = ('HOME', 'AWAY') if prefix == 'sp' else ('OVER', 'UNDER')
        if candidate in valid:
            return candidate

    rec_key = f'{prefix}_published_recommendation' if published else f'{prefix}_recommendation'
    rec = row.get(rec_key)
    if _is_blank(rec):
        return None
    text = str(rec).upper()
    for token in (('HOME', 'AWAY') if prefix == 'sp' else ('OVER', 'UNDER')):
        if token in text:
            return token
    return None


def _pick_profit_per_unit(row: Any, prefix: str, side: Optional[str] = None,
                          published: bool = False) -> Optional[float]:
    """Return profit per 1-unit stake for the picked side, or None if unknown."""
    pair = _parse_odds_pair(row.get('spread_odds' if prefix == 'sp' else 'total_odds'))
    if pair is None:
        return None
    side = side or _pick_side_from_row(row, prefix, published=published)
    if prefix == 'sp':
        idx = {'HOME': 0, 'AWAY': 1}.get(side)
    else:
        idx = {'OVER': 0, 'UNDER': 1}.get(side)
    if idx is None:
        return None
    return _odds_profit_per_unit(pair[idx], _is_decimal_odds_pair(pair))


def calculate_track_record(
    ledger_df: pd.DataFrame,
    published_only: bool = False,
    v3_only: bool = False,
    clash_filter: str = 'all',
    *args,
    **kwargs
) -> Dict[str, Any]:
    """Compute comprehensive performance metrics and win rates from ledger.

    ``net_units``/``roi_pct`` are the flat -110 baseline. The ``*_real``
    fields use the stored pick-side price (``spread_odds``/``total_odds`` plus
    ``*_pick_side`` or the recommendation) and are only defined for bets with
    usable odds; ``odds_bets``/``odds_coverage_pct`` report that coverage.

    ``overall`` counts every followed pick **except LEAN totals**, which are
    shadow-only and must not move the headline record. ``over_under`` still
    reports all O/U picks; use ``strong_ou`` for the published total record.

    Args:
        ledger_df: Ledger DataFrame.
        published_only: If True, computes metrics strictly on published picks
            (sp_is_published / ou_is_published with sp_published_result / ou_published_result).
        v3_only: If True, filters strictly to the current MODEL_VERSION.
        clash_filter: 'all' (default), 'exclude' (only picks whose market did NOT
            conflict with line movement) or 'only' (only clash picks).
    """
    if 'clash_filter' in kwargs:
        clash_filter = kwargs['clash_filter']
    if 'published_only' in kwargs:
        published_only = kwargs['published_only']
    if 'v3_only' in kwargs:
        v3_only = kwargs['v3_only']
    if clash_filter not in ('all', 'exclude', 'only'):
        clash_filter = 'all'

    def _empty_subset() -> Dict[str, Any]:
        return {
            'bets': 0, 'wins': 0, 'losses': 0, 'pushes': 0,
            'win_rate': 0.0, 'net_units': 0.0, 'roi_pct': 0.0,
            'net_units_real': 0.0, 'roi_pct_real': 0.0,
            'odds_bets': 0, 'odds_decided': 0, 'odds_coverage_pct': 0.0,
        }

    empty_stats = {
        'total_predictions': 0,
        'graded_games': 0,
        'pending_games': 0,
    }
    for key in (
        'overall', 'strong', 'lean', 'over_under', 'spread',
        'strong_spread', 'strong_ou', 'lean_spread', 'lean_ou', 'verdict',
    ):
        empty_stats[key] = _empty_subset()

    if ledger_df is None or ledger_df.empty:
        return empty_stats

    df_calc = ledger_df.copy()
    if v3_only:
        if 'model_version' in df_calc.columns:
            df_calc = df_calc[df_calc['model_version'].astype(str) == MODEL_VERSION]
        if df_calc.empty:
            return empty_stats

    if published_only or clash_filter != 'all':
        df_calc = ensure_published_columns(df_calc, derive=True)

    def _calc_subset(records: List[Tuple[str, Optional[float]]]) -> Dict[str, Any]:
        valid = [(r, p) for r, p in records if r in ('WIN', 'LOSS', 'PUSH')]
        w = sum(1 for r, _ in valid if r == 'WIN')
        l = sum(1 for r, _ in valid if r == 'LOSS')
        p = sum(1 for r, _ in valid if r == 'PUSH')
        decided = w + l
        wr = round(w / decided * 100.0, 1) if decided > 0 else 0.0
        # Flat -110 baseline: risk 1.0 to win 0.9091.
        net = round(w * 0.9091 - l * 1.0, 2)
        total_risked = decided * 1.0
        roi = round(net / total_risked * 100.0, 1) if total_risked > 0 else 0.0

        # Real-odds view: only bets whose pick-side price is known.
        real_pnl = 0.0
        real_decided = 0
        odds_bets = 0
        for r, profit in valid:
            if profit is None:
                continue
            odds_bets += 1
            if r == 'WIN':
                real_pnl += profit
                real_decided += 1
            elif r == 'LOSS':
                real_pnl -= 1.0
                real_decided += 1
        real_net = round(real_pnl, 2)
        real_roi = round(real_pnl / real_decided * 100.0, 1) if real_decided > 0 else 0.0
        coverage = round(odds_bets / len(valid) * 100.0, 1) if valid else 0.0

        return {
            'bets': decided + p,
            'wins': w,
            'losses': l,
            'pushes': p,
            'win_rate': wr,
            'net_units': net,
            'roi_pct': roi,
            'net_units_real': real_net,
            'roi_pct_real': real_roi,
            'odds_bets': odds_bets,
            'odds_decided': real_decided,
            'odds_coverage_pct': coverage,
        }

    graded = df_calc[df_calc['status'] == 'GRADED']
    pending_count = len(df_calc[df_calc['status'] != 'GRADED'])

    all_results = []
    ou_results = []
    sp_results = []
    verdict_results = []
    strong_results = []
    lean_results = []
    strong_sp_results = []
    strong_ou_results = []
    lean_sp_results = []
    lean_ou_results = []

    for _, row in graded.iterrows():
        if published_only:
            ou_pub = _as_bool(row.get('ou_is_published'))
            sp_pub = _as_bool(row.get('sp_is_published'))
            ou_r = row.get('ou_published_result')
            sp_r = row.get('sp_published_result')
            v_r = row.get('verdict_result') if (ou_pub or sp_pub) else None
            ou_rec = str(row.get('ou_published_recommendation', ''))
            sp_rec = str(row.get('sp_published_recommendation', ''))
            if not ou_pub:
                ou_r = 'SKIPPED'
            if not sp_pub:
                sp_r = 'SKIPPED'
        else:
            ou_r = row.get('ou_result')
            sp_r = row.get('sp_result')
            v_r = row.get('verdict_result')
            ou_rec = str(row.get('ou_recommendation', ''))
            sp_rec = str(row.get('sp_recommendation', ''))

        sp_clash = _as_bool(row.get('sp_clash_flag'))
        ou_clash = _as_bool(row.get('ou_clash_flag'))
        if clash_filter == 'exclude':
            if sp_clash:
                sp_r = 'SKIPPED'
            if ou_clash:
                ou_r = 'SKIPPED'
        elif clash_filter == 'only':
            if not sp_clash:
                sp_r = 'SKIPPED'
            if not ou_clash:
                ou_r = 'SKIPPED'

        sp_profit = _pick_profit_per_unit(row, 'sp', published=published_only)
        ou_profit = _pick_profit_per_unit(row, 'ou', published=published_only)

        if ou_r in ['WIN', 'LOSS', 'PUSH']:
            ou_results.append((ou_r, ou_profit))
            # Overall excludes LEAN totals: they are shadow-only and must not
            # inflate/penalise the headline record. STRONG totals still count.
            if 'LEAN' not in ou_rec.upper():
                all_results.append((ou_r, ou_profit))
            if 'STRONG' in ou_rec:
                strong_results.append((ou_r, ou_profit))
                strong_ou_results.append((ou_r, ou_profit))
            elif 'LEAN' in ou_rec:
                lean_results.append((ou_r, ou_profit))
                lean_ou_results.append((ou_r, ou_profit))

        if sp_r in ['WIN', 'LOSS', 'PUSH']:
            sp_results.append((sp_r, sp_profit))
            all_results.append((sp_r, sp_profit))
            if 'STRONG' in sp_rec:
                strong_results.append((sp_r, sp_profit))
                strong_sp_results.append((sp_r, sp_profit))
            elif 'LEAN' in sp_rec:
                lean_results.append((sp_r, sp_profit))
                lean_sp_results.append((sp_r, sp_profit))

        if v_r in ['WIN', 'LOSS', 'PUSH']:
            verdict_results.append((v_r, ou_profit))

    return {
        'total_predictions': len(df_calc),
        'graded_games': len(graded),
        'pending_games': pending_count,
        'overall': _calc_subset(all_results),
        'strong': _calc_subset(strong_results),
        'lean': _calc_subset(lean_results),
        'over_under': _calc_subset(ou_results),
        'spread': _calc_subset(sp_results),
        'strong_spread': _calc_subset(strong_sp_results),
        'strong_ou': _calc_subset(strong_ou_results),
        'lean_spread': _calc_subset(lean_sp_results),
        'lean_ou': _calc_subset(lean_ou_results),
        'verdict': _calc_subset(verdict_results)
    }


def get_available_ledger_dates(ledger_df: pd.DataFrame) -> List[str]:
    """Return sorted list of unique dates from ledger in descending order."""
    if ledger_df is None or ledger_df.empty or 'date' not in ledger_df.columns:
        return []
    dates = [str(d).strip() for d in ledger_df['date'].dropna().unique() if str(d).strip() != '']
    return sorted(dates, reverse=True)


def backfill_season_history(analyzer: Any) -> int:
    """Backfill predictions and grading for finished 2025-26 season games."""
    from collectors.espn_collector import ESPNCollector
    collector = ESPNCollector()

    recent_games_path = os.path.join(RAW_DIR, 'espn_recent_games.csv')
    if not os.path.exists(recent_games_path):
        logger.warning(f"No recent games file at {recent_games_path} for backfill.")
        return 0

    games_df = pd.read_csv(recent_games_path)
    if games_df.empty:
        return 0

    # Filter to completed regular season games
    completed = games_df[
        (pd.to_numeric(games_df['home_score'], errors='coerce') > 0) &
        (pd.to_numeric(games_df['away_score'], errors='coerce') > 0)
    ].copy()

    logger.info(f"Starting historical backfill for {len(completed)} completed games...")
    count_new = 0
    ledger_df = load_ledger()
    existing_gids = set(ledger_df['game_id'].astype(str).tolist()) if not ledger_df.empty else set()

    new_rows = []
    for _, game in completed.iterrows():
        gid = str(game.get('game_id', '')).strip()
        if not gid or gid in existing_gids:
            continue

        raw_home = game.get('home_team', 'Unknown')
        raw_away = game.get('away_team', 'Unknown')
        home = normalize_team_name(raw_home) or raw_home
        away = normalize_team_name(raw_away) or raw_away

        h_score = float(game.get('home_score'))
        a_score = float(game.get('away_score'))
        act_total = h_score + a_score
        act_margin = h_score - a_score

        # Get lines
        raw_sp = game.get('spread')
        raw_ou = game.get('over_under')
        sp_val = calculate_home_spread(raw_sp, home, away)
        ou_val = float(raw_ou) if pd.notna(raw_ou) else None

        # Fetch pickcenter line movement if available
        lm_data = {}
        try:
            lm_data = collector.get_game_line_movement(str(gid))
        except Exception:
            pass

        open_total = lm_data.get('open_total')
        open_spread = lm_data.get('open_spread')
        if sp_val is None:
            sp_val = lm_data.get('current_spread') or lm_data.get('open_spread')
        if ou_val is None:
            ou_val = lm_data.get('current_total') or lm_data.get('open_total')

        if sp_val is None and ou_val is None:
            continue

        date_val = str(game.get('date', ''))[:10]

        try:
            analysis = analyzer.full_matchup_analysis(
                home_team=home,
                away_team=away,
                spread_line=sp_val,
                over_under_line=ou_val,
                open_spread=open_spread,
                open_line=open_total
            )
        except Exception:
            continue

        ou_res = analysis.get('over_under') or {}
        sp_res = analysis.get('spread') or {}
        ou_lm = ou_res.get('line_movement') or {}
        sp_lm = sp_res.get('line_movement') or {}

        ou_pick = ou_res.get('recommendation')
        sp_pick = sp_res.get('recommendation')
        v_pick = ou_lm.get('verdict')

        ou_grade = grade_over_under_pick(ou_pick, ou_val, act_total)
        sp_grade = grade_spread_pick(sp_pick, sp_val, act_margin)
        v_grade = grade_verdict_pick(v_pick, ou_pick, ou_val, act_total)

        new_rows.append({
            'game_id': gid,
            'date': date_val,
            'home_team': home,
            'away_team': away,
            'spread_line': sp_val,
            'total_line': ou_val,
            'ou_recommendation': ou_pick,
            'ou_edge': round(ou_res.get('total_edge', 0.0), 2) if ou_res.get('total_edge') is not None else None,
            'ou_win_prob': round(ou_res.get('win_prob', 0.5), 4) if ou_res.get('win_prob') is not None else None,
            'ou_model_prob': round(ou_res['model_prob'], 4) if ou_res.get('model_prob') is not None else None,
            'ou_verdict': v_pick,
            'sp_recommendation': sp_pick,
            'sp_cover_edge': round(sp_res.get('cover_edge', 0.0), 2) if sp_res.get('cover_edge') is not None else None,
            'sp_win_prob': round(sp_res.get('win_prob', 0.5), 4) if sp_res.get('win_prob') is not None else None,
            'sp_model_prob': round(sp_res['model_prob'], 4) if sp_res.get('model_prob') is not None else None,
            'sp_verdict': sp_lm.get('verdict'),
            'home_score': h_score,
            'away_score': a_score,
            'actual_total': act_total,
            'actual_margin': act_margin,
            'ou_result': ou_grade,
            'sp_result': sp_grade,
            'verdict_result': v_grade,
            'status': 'GRADED'
        })
        existing_gids.add(gid)
        count_new += 1

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        ledger_df = pd.concat([ledger_df, new_df], ignore_index=True)
        save_ledger(ledger_df)
        logger.info(f"Backfilled {count_new} completed games into predictions ledger.")

    return count_new


def calculate_daily_performance_report(ledger_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Calculate rolling daily performance metrics (Rolling 7d, 14d, 30d, Tier breakdown - Phase 4.2)."""
    df = ledger_df if ledger_df is not None else load_ledger()
    if df.empty:
        return {'status': 'EMPTY_LEDGER', 'rolling_7d': {}, 'rolling_14d': {}, 'rolling_30d': {}}

    graded = df[df['status'] == 'GRADED'].copy()
    if graded.empty:
        return {'status': 'NO_GRADED_GAMES', 'rolling_7d': {}, 'rolling_14d': {}, 'rolling_30d': {}}

    graded['dt'] = pd.to_datetime(graded['date'], errors='coerce')
    graded.sort_values(by='dt', inplace=True)
    latest_dt = graded['dt'].max()

    def _eval_period(period_df: pd.DataFrame) -> Dict[str, Any]:
        records = []
        for _, r in period_df.iterrows():
            for prefix, res_col in (('sp', 'sp_result'), ('ou', 'ou_result')):
                val = r.get(res_col)
                if val in ('WIN', 'LOSS', 'PUSH'):
                    records.append((val, _pick_profit_per_unit(r, prefix)))
        results = [v for v, _ in records]
        pnl_units = sum(
            0.9091 if v == 'WIN' else (-1.0 if v == 'LOSS' else 0.0)
            for v in results
        )
        n_graded = len([x for x in results if x in ('WIN', 'LOSS')])
        n_wins = results.count('WIN')
        wr = round(n_wins / n_graded * 100.0, 1) if n_graded > 0 else 0.0
        roi = round(pnl_units / n_graded * 100.0, 1) if n_graded > 0 else 0.0

        real_records = [(v, p) for v, p in records if p is not None]
        real_pnl = sum(
            p if v == 'WIN' else (-1.0 if v == 'LOSS' else 0.0)
            for v, p in real_records
        )
        real_decided = len([v for v, _ in real_records if v in ('WIN', 'LOSS')])
        odds_bets = len(real_records)
        coverage = round(odds_bets / len(results) * 100.0, 1) if results else 0.0
        return {
            'total_bets': len(results),
            'graded_bets': n_graded,
            'wins': n_wins,
            'losses': results.count('LOSS'),
            'pushes': results.count('PUSH'),
            'win_rate': wr,
            'pnl_units': round(pnl_units, 2),
            'roi_pct': roi,
            'pnl_units_real': round(real_pnl, 2),
            'roi_pct_real': round(real_pnl / real_decided * 100.0, 1) if real_decided > 0 else 0.0,
            'odds_bets': odds_bets,
            'odds_coverage_pct': coverage,
        }

    cutoff_7d = latest_dt - pd.Timedelta(days=7)
    cutoff_14d = latest_dt - pd.Timedelta(days=14)
    cutoff_30d = latest_dt - pd.Timedelta(days=30)

    report_7d = _eval_period(graded[graded['dt'] >= cutoff_7d])
    report_14d = _eval_period(graded[graded['dt'] >= cutoff_14d])
    report_30d = _eval_period(graded[graded['dt'] >= cutoff_30d])

    track_all = calculate_track_record(graded)

    return {
        'status': 'OK',
        'as_of_date': latest_dt.strftime('%Y-%m-%d') if pd.notna(latest_dt) else None,
        'rolling_7d': report_7d,
        'rolling_14d': report_14d,
        'rolling_30d': report_30d,
        'strong_tier': track_all.get('strong', {}),
        'lean_tier': track_all.get('lean', {}),
        'overall': track_all.get('overall', {})
    }
