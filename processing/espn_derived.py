"""Derive season stats from the ESPN box-score backup cache.

This module is display/backup/monitoring only. Its outputs live under
``data/derived/`` and are never read by the v4 freshness gate, kill switch,
projection model, alert pipeline, or ledger. ``POSSESSION_SCALE`` was fitted
once against the official ``nba_api_advanced.csv`` snapshot on the matching
502-game set (2027-01-01) and must not be tuned to change model output.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from config import normalize_team_name
from processing.player_rating import normalize_name
from processing.snapshot_metadata import (
    get_snapshot_timestamp,
    load_metadata,
)

logger = logging.getLogger(__name__)

SOURCE_LABEL = 'ESPN box score (derived)'
# Calibrated on the 502-game snapshot that matched nba_api_advanced.csv:
# raw_poss = FGA + 0.44*FTA - OREB + TOV (TOV includes team turnovers).
# Ratings = raw_rating / scale; pace = raw_pace * scale.
POSSESSION_SCALE = 0.979414

TEAM_BOX_FILENAME = 'espn_team_box.csv'
PLAYER_BOX_FILENAME = 'espn_player_box.csv'
BOX_METADATA_FILENAME = 'espn_boxscore_meta.json'
# 2026-27 NBA Cup championship (BOS-SAS, 2026-12-12). The box-score collector
# excludes it by payload gameNote, so coverage checks must not flag it.
KNOWN_EXCLUDED_GAME_IDS = frozenset({'401909456'})

DERIVED_DIR_NAME = 'derived'
TEAM_SEASON_FILENAME = 'espn_team_season.csv'
PLAYER_SEASON_FILENAME = 'espn_player_season.csv'
DERIVED_META_FILENAME = 'espn_derived_meta.json'

TEAM_BOX_REQUIRED = [
    'game_id', 'game_date', 'team_id', 'team_name', 'team_abbr', 'period',
    'points', 'fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta', 'reb', 'oreb',
    'dreb', 'ast', 'stl', 'blk', 'tov', 'pf',
]
PLAYER_BOX_REQUIRED = [
    'game_id', 'game_date', 'team_id', 'team_name', 'team_abbr', 'athlete_id',
    'player_name', 'did_not_play', 'min_missing', 'minutes', 'pts', 'fgm',
    'fga', 'fg3m', 'fg3a', 'ftm', 'fta', 'reb', 'ast', 'tov', 'stl', 'blk',
    'oreb', 'dreb', 'pf', 'plus_minus',
]
TEAM_NUMERIC = [
    'period', 'points', 'fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta', 'reb',
    'oreb', 'dreb', 'ast', 'stl', 'blk', 'tov', 'pf',
]
PLAYER_NUMERIC = [
    'minutes', 'pts', 'fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta', 'reb',
    'ast', 'tov', 'stl', 'blk', 'oreb', 'dreb', 'pf', 'plus_minus',
]

TEAM_SEASON_COLUMNS = [
    'team', 'team_abbr', 'games_played', 'wins', 'losses', 'win_pct',
    'points', 'opp_points', 'points_pg', 'opp_points_pg', 'poss', 'minutes',
    'pace', 'off_rating', 'def_rating', 'net_rating', 'fgm', 'fga', 'fg3m',
    'fg3a', 'ftm', 'fta', 'reb', 'oreb', 'dreb', 'ast', 'stl', 'blk', 'tov',
    'pf', 'efg_pct', 'ts_pct', 'pie', 'source',
]
PLAYER_SEASON_COLUMNS = [
    'athlete_id', 'player_name', 'player_key', 'team_name', 'team_abbr',
    'games_played', 'minutes', 'points', 'rebounds', 'assists', 'steals',
    'blocks', 'fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta', 'oreb', 'dreb',
    'turnovers', 'personal_fouls', 'plus_minus', 'eff_total', 'eff_pg',
    'points_pg', 'rebounds_pg', 'assists_pg', 'fg_pct', 'fg3_pct', 'ft_pct',
    'source',
]


def _default_raw_dir() -> str:
    try:
        from config import RAW_DIR
        return RAW_DIR
    except Exception:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base, 'data', 'raw')


def _resolve_raw_dir(raw_dir: Optional[str] = None) -> str:
    return raw_dir or _default_raw_dir()


def _resolve_derived_dir(
    raw_dir: Optional[str] = None, derived_dir: Optional[str] = None
) -> str:
    if derived_dir:
        return derived_dir
    return os.path.join(
        os.path.dirname(_resolve_raw_dir(raw_dir).rstrip('/\\')),
        DERIVED_DIR_NAME,
    )


def _iso_utc(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        ts = pd.Timestamp(value)
    except Exception:
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC')
    else:
        ts = ts.tz_localize('UTC')
    return ts.isoformat().replace('+00:00', 'Z')


def _read_json(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            payload = json.load(fh)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    text = series.fillna(False).astype(str).str.strip().str.lower()
    return text.isin(['true', '1', 'yes', 'y'])


def _load_box_csv(path: str, required: List[str]) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f'Missing ESPN box-score cache: {path}')
    try:
        df = pd.read_csv(
            path,
            dtype={'game_id': str, 'team_id': str, 'athlete_id': str},
        )
    except Exception as exc:
        raise ValueError(f'Unreadable ESPN box-score cache {path}: {exc}') from exc
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f'ESPN box-score cache {path} missing columns: {missing}')
    if df.empty:
        raise ValueError(f'ESPN box-score cache is empty: {path}')
    if 'game_id' in df.columns:
        df['game_id'] = df['game_id'].astype(str)
    if 'team_id' in df.columns:
        df['team_id'] = df['team_id'].astype(str)
    if 'athlete_id' in df.columns:
        df['athlete_id'] = df['athlete_id'].astype(str)
    if 'game_date' in df.columns:
        df['game_date'] = df['game_date'].fillna('').astype(str)
    return df


def load_boxscore_frames(
    raw_dir: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = _resolve_raw_dir(raw_dir)
    team_df = _load_box_csv(
        os.path.join(raw, TEAM_BOX_FILENAME), TEAM_BOX_REQUIRED
    )
    player_df = _load_box_csv(
        os.path.join(raw, PLAYER_BOX_FILENAME), PLAYER_BOX_REQUIRED
    )
    return team_df, player_df


def build_team_season(team_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate team box rows into one calibrated season row per team."""
    if team_df is None or team_df.empty:
        return pd.DataFrame(columns=TEAM_SEASON_COLUMNS)
    missing = [col for col in TEAM_BOX_REQUIRED if col not in team_df.columns]
    if missing:
        raise ValueError(f'Team box data missing columns: {missing}')

    df = team_df.copy()
    df['game_id'] = df['game_id'].astype(str)
    df['team_id'] = df['team_id'].astype(str)
    df['game_date'] = df['game_date'].fillna('').astype(str)
    for col in TEAM_NUMERIC:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
    df = df.drop_duplicates(subset=['game_id', 'team_id'], keep='last')
    df['team_norm'] = df['team_name'].apply(
        lambda name: normalize_team_name(name) or str(name).strip()
        if pd.notna(name) else ''
    )
    df = df[df['team_norm'].astype(str).str.len() > 0].copy()

    counts = df.groupby('game_id')['team_id'].transform('nunique')
    df = df[counts == 2].copy()
    if df.empty:
        return pd.DataFrame(columns=TEAM_SEASON_COLUMNS)

    df = df.sort_values(
        ['game_date', 'game_id', 'team_id'], kind='mergesort'
    )
    pairs = df[['game_id', 'team_norm']].drop_duplicates()
    opponents = pairs.merge(pairs, on='game_id', suffixes=('', '_opp'))
    opponents = opponents[
        opponents['team_norm'] != opponents['team_norm_opp']
    ][['game_id', 'team_norm', 'team_norm_opp']]
    df = df.merge(opponents, on=['game_id', 'team_norm'], how='inner')
    opp_points = df[['game_id', 'team_norm', 'points']].rename(
        columns={'team_norm': 'team_norm_opp', 'points': 'opp_points'}
    )
    df = df.merge(
        opp_points.drop_duplicates(subset=['game_id', 'team_norm_opp']),
        on=['game_id', 'team_norm_opp'],
        how='left',
    )
    df = df[df['opp_points'].notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=TEAM_SEASON_COLUMNS)

    period = pd.to_numeric(df['period'], errors='coerce').fillna(4)
    df['game_min'] = 48.0 + 5.0 * (period - 4).clip(lower=0)
    df['raw_poss'] = df['fga'] + 0.44 * df['fta'] - df['oreb'] + df['tov']
    df['poss'] = df['raw_poss'] * POSSESSION_SCALE
    df['win'] = (df['points'] > df['opp_points']).astype(int)
    df['loss'] = (df['points'] < df['opp_points']).astype(int)
    df['pie_num'] = (
        df['points'] + df['fgm'] + df['ftm'] - df['fga'] - df['fta']
        + df['dreb'] + 0.5 * df['oreb'] + df['ast'] + df['stl']
        + 0.5 * df['blk'] - df['pf'] - df['tov']
    )
    df['pie_den'] = df.groupby('game_id')['pie_num'].transform('sum')

    agg = df.groupby('team_norm', sort=True).agg(
        team_abbr=('team_abbr', 'last'),
        games_played=('game_id', 'nunique'),
        wins=('win', 'sum'),
        losses=('loss', 'sum'),
        points=('points', 'sum'),
        opp_points=('opp_points', 'sum'),
        poss=('poss', 'sum'),
        game_min=('game_min', 'sum'),
        fgm=('fgm', 'sum'),
        fga=('fga', 'sum'),
        fg3m=('fg3m', 'sum'),
        fg3a=('fg3a', 'sum'),
        ftm=('ftm', 'sum'),
        fta=('fta', 'sum'),
        reb=('reb', 'sum'),
        oreb=('oreb', 'sum'),
        dreb=('dreb', 'sum'),
        ast=('ast', 'sum'),
        stl=('stl', 'sum'),
        blk=('blk', 'sum'),
        tov=('tov', 'sum'),
        pf=('pf', 'sum'),
        pie_num=('pie_num', 'sum'),
        pie_den=('pie_den', 'sum'),
    ).reset_index().rename(columns={'team_norm': 'team'})

    games = agg['games_played'].where(agg['games_played'] > 0)
    agg['win_pct'] = (agg['wins'] / (agg['wins'] + agg['losses'])).fillna(0.0)
    agg['points_pg'] = (agg['points'] / games).fillna(0.0)
    agg['opp_points_pg'] = (agg['opp_points'] / games).fillna(0.0)
    poss = agg['poss'].where(agg['poss'] > 0)
    agg['off_rating'] = (agg['points'] / poss * 100.0).fillna(0.0)
    agg['def_rating'] = (agg['opp_points'] / poss * 100.0).fillna(0.0)
    agg['net_rating'] = agg['off_rating'] - agg['def_rating']
    agg['pace'] = (
        48.0 * agg['poss'] / agg['game_min'].where(agg['game_min'] > 0)
    ).fillna(0.0)
    agg['minutes'] = agg['game_min'] * 5.0
    fga = agg['fga'].where(agg['fga'] > 0)
    fta = agg['fta'].where(agg['fta'] > 0)
    agg['efg_pct'] = (
        (agg['fgm'] + 0.5 * agg['fg3m']) / fga
    ).fillna(0.0)
    ts_den = 2.0 * (agg['fga'] + 0.44 * agg['fta'])
    agg['ts_pct'] = (agg['points'] / ts_den.where(ts_den > 0)).fillna(0.0)
    agg['pie'] = (
        agg['pie_num'] / agg['pie_den'].where(agg['pie_den'] > 0)
    ).fillna(0.0)
    agg['source'] = SOURCE_LABEL

    for col in [
        'wins', 'losses', 'games_played', 'fgm', 'fga', 'fg3m', 'fg3a',
        'ftm', 'fta', 'reb', 'oreb', 'dreb', 'ast', 'stl', 'blk', 'tov',
        'pf',
    ]:
        agg[col] = agg[col].round(0).astype(int)
    round4 = [
        'win_pct', 'points_pg', 'opp_points_pg', 'poss', 'minutes', 'pace',
        'off_rating', 'def_rating', 'net_rating', 'efg_pct', 'ts_pct',
    ]
    for col in round4:
        agg[col] = agg[col].round(4)
    for col in ['points', 'opp_points']:
        agg[col] = agg[col].round(2)
    agg['pie'] = agg['pie'].round(6)
    return agg[TEAM_SEASON_COLUMNS].reset_index(drop=True)


def build_player_season(player_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate played player box rows into one season row per athlete."""
    if player_df is None or player_df.empty:
        return pd.DataFrame(columns=PLAYER_SEASON_COLUMNS)
    missing = [
        col for col in PLAYER_BOX_REQUIRED if col not in player_df.columns
    ]
    if missing:
        raise ValueError(f'Player box data missing columns: {missing}')

    df = player_df.copy()
    df['game_id'] = df['game_id'].astype(str)
    df['team_id'] = df['team_id'].astype(str)
    df['athlete_id'] = df['athlete_id'].astype(str)
    df['game_date'] = df['game_date'].fillna('').astype(str)
    did_not_play = _as_bool(df['did_not_play'])
    min_missing = _as_bool(df['min_missing'])
    for col in PLAYER_NUMERIC:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
    df = df[
        (~did_not_play) & (~min_missing) & (df['athlete_id'].str.len() > 0)
    ].copy()
    if df.empty:
        return pd.DataFrame(columns=PLAYER_SEASON_COLUMNS)

    df = df.drop_duplicates(
        subset=['game_id', 'team_id', 'athlete_id'], keep='last'
    )
    df = df.sort_values(
        ['game_date', 'game_id', 'team_id', 'athlete_id'], kind='mergesort'
    )
    df['player_key'] = df['player_name'].apply(
        lambda name: normalize_name(str(name)) if pd.notna(name) else ''
    )

    agg = df.groupby('athlete_id', sort=True).agg(
        player_name=('player_name', 'first'),
        player_key=('player_key', 'first'),
        team_name=('team_name', lambda s: s.iloc[-1]),
        team_abbr=('team_abbr', lambda s: s.iloc[-1]),
        games_played=('game_id', 'nunique'),
        minutes=('minutes', 'sum'),
        points=('pts', 'sum'),
        rebounds=('reb', 'sum'),
        assists=('ast', 'sum'),
        steals=('stl', 'sum'),
        blocks=('blk', 'sum'),
        fgm=('fgm', 'sum'),
        fga=('fga', 'sum'),
        fg3m=('fg3m', 'sum'),
        fg3a=('fg3a', 'sum'),
        ftm=('ftm', 'sum'),
        fta=('fta', 'sum'),
        oreb=('oreb', 'sum'),
        dreb=('dreb', 'sum'),
        turnovers=('tov', 'sum'),
        personal_fouls=('pf', 'sum'),
        plus_minus=('plus_minus', 'sum'),
    ).reset_index()

    agg['eff_total'] = (
        agg['points'] + agg['rebounds'] + agg['assists'] + agg['steals']
        + agg['blocks'] - (agg['fga'] - agg['fgm'])
        - (agg['fta'] - agg['ftm']) - agg['turnovers']
    )
    games = agg['games_played'].where(agg['games_played'] > 0)
    agg['eff_pg'] = (agg['eff_total'] / games).fillna(0.0)
    agg['points_pg'] = (agg['points'] / games).fillna(0.0)
    agg['rebounds_pg'] = (agg['rebounds'] / games).fillna(0.0)
    agg['assists_pg'] = (agg['assists'] / games).fillna(0.0)
    fga = agg['fga'].where(agg['fga'] > 0)
    fg3a = agg['fg3a'].where(agg['fg3a'] > 0)
    fta = agg['fta'].where(agg['fta'] > 0)
    agg['fg_pct'] = (agg['fgm'] / fga).fillna(0.0)
    agg['fg3_pct'] = (agg['fg3m'] / fg3a).fillna(0.0)
    agg['ft_pct'] = (agg['ftm'] / fta).fillna(0.0)
    agg['source'] = SOURCE_LABEL

    for col in [
        'games_played', 'fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta', 'oreb',
        'dreb',
    ]:
        agg[col] = agg[col].round(0).astype(int)
    for col in [
        'minutes', 'points', 'rebounds', 'assists', 'steals', 'blocks',
        'turnovers', 'personal_fouls', 'plus_minus', 'eff_total', 'eff_pg',
        'points_pg', 'rebounds_pg', 'assists_pg', 'fg_pct', 'fg3_pct',
        'ft_pct',
    ]:
        agg[col] = agg[col].round(4)
    return agg[PLAYER_SEASON_COLUMNS].sort_values(
        ['player_key', 'player_name', 'athlete_id'], kind='mergesort'
    ).reset_index(drop=True)


def _write_outputs(
    outputs: List[tuple[str, str]],
) -> None:
    """Stage every output as .tmp, then replace together."""
    tmp_paths: List[tuple[str, str]] = []
    try:
        for path, content in outputs:
            tmp_path = path + '.tmp'
            with open(tmp_path, 'w', encoding='utf-8', newline='') as fh:
                fh.write(content)
            tmp_paths.append((tmp_path, path))
        for tmp_path, path in tmp_paths:
            os.replace(tmp_path, path)
    finally:
        for tmp_path, _ in tmp_paths:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


def build_and_write(
    raw_dir: Optional[str] = None,
    derived_dir: Optional[str] = None,
    snapshot_at: Any = None,
) -> Dict[str, Any]:
    """Build derived CSVs + metadata from the box-score cache.

    Skips rewriting when the source box-score metadata timestamp has not
    changed since the last successful build.
    """
    raw = _resolve_raw_dir(raw_dir)
    derived = _resolve_derived_dir(raw, derived_dir)
    team_path = os.path.join(derived, TEAM_SEASON_FILENAME)
    player_path = os.path.join(derived, PLAYER_SEASON_FILENAME)
    meta_path = os.path.join(derived, DERIVED_META_FILENAME)

    team_ts = get_snapshot_timestamp(
        TEAM_BOX_FILENAME, raw_dir=raw,
        metadata_filename=BOX_METADATA_FILENAME,
    )
    player_ts = get_snapshot_timestamp(
        PLAYER_BOX_FILENAME, raw_dir=raw,
        metadata_filename=BOX_METADATA_FILENAME,
    )
    source_iso = _iso_utc(team_ts or player_ts)
    existing_meta = _read_json(meta_path)
    existing_files_ready = all(
        os.path.exists(path) and os.path.getsize(path) > 0
        for path in (team_path, player_path)
    )
    if (
        source_iso is not None
        and existing_meta.get('source_snapshot_at') == source_iso
        and existing_meta.get('source_label') == SOURCE_LABEL
        and existing_meta.get('possession_scale') == POSSESSION_SCALE
        and existing_files_ready
    ):
        return {
            'updated': False,
            'source_label': SOURCE_LABEL,
            'source_snapshot_at': source_iso,
            'built_at': existing_meta.get('built_at'),
            'games': existing_meta.get('games'),
            'team_rows': existing_meta.get('team_rows'),
            'player_rows': existing_meta.get('player_rows'),
        }

    team_box, player_box = load_boxscore_frames(raw)
    team_season = build_team_season(team_box)
    player_season = build_player_season(player_box)
    if team_season.empty or player_season.empty:
        raise ValueError('Derived season tables are empty; cache left untouched')

    built_at = _iso_utc(snapshot_at or datetime.now(timezone.utc))
    games = int(round(team_season['games_played'].sum() / 2.0))
    meta = {
        'source_label': SOURCE_LABEL,
        'source_files': [TEAM_BOX_FILENAME, PLAYER_BOX_FILENAME],
        'source_snapshot_at': source_iso,
        'built_at': built_at,
        'possession_scale': POSSESSION_SCALE,
        'games': games,
        'team_rows': int(len(team_season)),
        'player_rows': int(len(player_season)),
    }
    os.makedirs(derived, exist_ok=True)
    _write_outputs([
        (team_path, team_season.to_csv(index=False)),
        (player_path, player_season.to_csv(index=False)),
        (meta_path, json.dumps(meta, indent=2, sort_keys=True) + '\n'),
    ])
    return {
        'updated': True,
        **meta,
    }


def measure_backup_health(
    raw_dir: Optional[str] = None,
    derived_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Independent health check for the ESPN box-score backup/derived path.

    Never read by the v4 freshness gate or alert kill switch.
    """
    raw = _resolve_raw_dir(raw_dir)
    derived = _resolve_derived_dir(raw, derived_dir)
    errors: List[str] = []
    warnings: List[str] = []

    meta_entries = load_metadata(raw, BOX_METADATA_FILENAME)
    team_ts = get_snapshot_timestamp(
        TEAM_BOX_FILENAME, raw_dir=raw,
        metadata_filename=BOX_METADATA_FILENAME,
    )
    player_ts = get_snapshot_timestamp(
        PLAYER_BOX_FILENAME, raw_dir=raw,
        metadata_filename=BOX_METADATA_FILENAME,
    )
    metadata_present = bool(meta_entries) and team_ts is not None
    if not metadata_present:
        errors.append('missing or invalid espn_boxscore_meta.json')
    elif player_ts is None:
        errors.append('player box snapshot timestamp missing')
    elif _iso_utc(team_ts) != _iso_utc(player_ts):
        errors.append('team/player box snapshot timestamps differ')

    source_ts = team_ts or player_ts
    source_iso = _iso_utc(source_ts)
    metadata_age_hours = None
    if source_ts is not None:
        now = pd.Timestamp.now(tz='UTC')
        ts = source_ts if source_ts.tzinfo is not None else source_ts.tz_localize('UTC')
        metadata_age_hours = round(
            max(0.0, (now - ts.tz_convert('UTC')).total_seconds() / 3600.0), 2
        )

    team_path = os.path.join(raw, TEAM_BOX_FILENAME)
    player_path = os.path.join(raw, PLAYER_BOX_FILENAME)
    team_df = pd.DataFrame()
    player_df = pd.DataFrame()
    try:
        team_df = _load_box_csv(team_path, TEAM_BOX_REQUIRED)
    except Exception as exc:
        errors.append(str(exc))
    try:
        player_df = _load_box_csv(player_path, PLAYER_BOX_REQUIRED)
    except Exception as exc:
        errors.append(str(exc))

    games = 0
    team_rows = int(len(team_df))
    player_rows = int(len(player_df))
    latest_game_date = None
    team_games = set()
    player_games = set()
    if not team_df.empty:
        games = int(team_df['game_id'].nunique())
        team_games = set(team_df['game_id'].astype(str))
        latest_game_date = str(team_df['game_date'].max() or '') or None
        dup_team = int(team_df.duplicated(
            subset=['game_id', 'team_id']
        ).sum())
        if dup_team:
            errors.append(f'{dup_team} duplicate team box rows')
        if team_rows != games * 2:
            errors.append(
                f'team rows {team_rows} != 2 * games {games}'
            )
        per_game = team_df.groupby('game_id')['team_id'].nunique()
        if (per_game != 2).any():
            errors.append('some games do not have exactly two teams')
    if not player_df.empty:
        player_games = set(player_df['game_id'].astype(str))
        dup_player = int(player_df.duplicated(
            subset=['game_id', 'team_id', 'athlete_id']
        ).sum())
        if dup_player:
            errors.append(f'{dup_player} duplicate player box rows')
        if player_games != team_games:
            missing_players = sorted(team_games - player_games)
            missing_teams = sorted(player_games - team_games)
            errors.append(
                'team/player games mismatch '
                f'(missing player={missing_players[:3]}, '
                f'missing team={missing_teams[:3]})'
            )

    pending_ids: List[str] = []
    excluded_ids: List[str] = []
    schedule_path = os.path.join(raw, 'espn_recent_games.csv')
    if os.path.exists(schedule_path) and team_games:
        try:
            schedule = pd.read_csv(schedule_path, dtype={'game_id': str})
            if {'game_id', 'status'}.issubset(schedule.columns):
                mask = schedule['status'].astype(str).str.upper().str.contains(
                    'FINAL'
                )
                if 'season_type' in schedule.columns:
                    season_type = pd.to_numeric(
                        schedule['season_type'], errors='coerce'
                    )
                    mask &= (season_type == 2)
                final_ids = set(
                    schedule.loc[mask, 'game_id'].astype(str)
                )
                missing_ids = final_ids - team_games
                excluded_ids = sorted(
                    missing_ids & set(KNOWN_EXCLUDED_GAME_IDS)
                )
                pending_ids = sorted(
                    missing_ids - set(KNOWN_EXCLUDED_GAME_IDS)
                )
        except Exception as exc:
            warnings.append(f'could not read schedule for coverage check: {exc}')
    if pending_ids:
        warnings.append(
            f'{len(pending_ids)} final regular-season games not in box cache'
        )
    if metadata_age_hours is not None and metadata_age_hours > 72 and pending_ids:
        warnings.append(
            f'box metadata is {metadata_age_hours:.1f}h old with pending finals'
        )

    derived_team_path = os.path.join(derived, TEAM_SEASON_FILENAME)
    derived_player_path = os.path.join(derived, PLAYER_SEASON_FILENAME)
    derived_meta_path = os.path.join(derived, DERIVED_META_FILENAME)
    derived_meta = _read_json(derived_meta_path)
    derived_info: Dict[str, Any] = {
        'team_file': os.path.exists(derived_team_path),
        'player_file': os.path.exists(derived_player_path),
        'metadata': bool(derived_meta),
        'source_snapshot_at': derived_meta.get('source_snapshot_at'),
        'built_at': derived_meta.get('built_at'),
        'team_rows': None,
        'player_rows': None,
        'current': False,
    }
    if not derived_info['team_file']:
        errors.append('missing derived team season file')
    else:
        try:
            d_team = pd.read_csv(derived_team_path)
            derived_info['team_rows'] = int(len(d_team))
            if d_team.empty:
                errors.append('derived team season file is empty')
        except Exception as exc:
            errors.append(f'unreadable derived team season file: {exc}')
    if not derived_info['player_file']:
        errors.append('missing derived player season file')
    else:
        try:
            d_player = pd.read_csv(derived_player_path)
            derived_info['player_rows'] = int(len(d_player))
            if d_player.empty:
                errors.append('derived player season file is empty')
        except Exception as exc:
            errors.append(f'unreadable derived player season file: {exc}')
    if not derived_meta:
        errors.append('missing or invalid espn_derived_meta.json')
    else:
        if derived_meta.get('source_label') != SOURCE_LABEL:
            errors.append('derived source label mismatch')
        if source_iso is not None:
            derived_info['current'] = (
                derived_meta.get('source_snapshot_at') == source_iso
            )
            if not derived_info['current']:
                errors.append('derived season files are stale vs box cache')
        if (
            derived_meta.get('games') != games
            or derived_meta.get('team_rows') != derived_info['team_rows']
            or derived_meta.get('player_rows') != derived_info['player_rows']
        ):
            errors.append('derived metadata counts do not match files')

    ok = len(errors) == 0
    status = 'error' if errors else ('warn' if warnings else 'ok')
    return {
        'ok': ok,
        'status': status,
        'source_label': SOURCE_LABEL,
        'metadata_timestamp': source_iso,
        'metadata_age_hours': metadata_age_hours,
        'games': games,
        'team_rows': team_rows,
        'player_rows': player_rows,
        'latest_game_date': latest_game_date,
        'pending_final_games': len(pending_ids),
        'pending_final_game_ids': pending_ids[:10],
        'known_excluded_games': len(excluded_ids),
        'derived': derived_info,
        'warnings': warnings,
        'errors': errors,
    }


def log_backup_health(
    raw_dir: Optional[str] = None,
    derived_dir: Optional[str] = None,
    log: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    log = log or logger
    result = measure_backup_health(raw_dir=raw_dir, derived_dir=derived_dir)
    message = (
        "ESPN boxscore backup health: status=%s games=%d team_rows=%d "
        "player_rows=%d age_hours=%s pending_finals=%d derived_current=%s"
    )
    args = (
        result['status'],
        result['games'],
        result['team_rows'],
        result['player_rows'],
        result['metadata_age_hours'],
        result['pending_final_games'],
        result['derived']['current'],
    )
    if result['ok'] and not result['warnings']:
        log.info(message, *args)
    else:
        log.warning(
            message + " warnings=%s errors=%s",
            *args, result['warnings'], result['errors'],
        )
    return result
