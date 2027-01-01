"""Incremental ESPN box-score backup collector.

Writes only ``espn_team_box.csv`` / ``espn_player_box.csv`` and records their
timestamps in a separate ``espn_boxscore_meta.json`` sidecar. The v4 freshness,
kill-switch, projection and ledger paths never read these files.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

from processing.snapshot_metadata import record_snapshots

logger = logging.getLogger(__name__)

TEAM_COLUMNS = [
    'game_id', 'game_date', 'team_id', 'team_name', 'team_abbr', 'home_away',
    'period', 'points', 'fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta',
    'reb', 'oreb', 'dreb', 'ast', 'stl', 'blk', 'tov', 'team_tov', 'pf',
]
PLAYER_COLUMNS = [
    'game_id', 'game_date', 'team_id', 'team_name', 'team_abbr', 'athlete_id',
    'player_name', 'did_not_play', 'min_missing', 'active', 'starter',
    'minutes', 'pts', 'fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta',
    'reb', 'ast', 'tov', 'stl', 'blk', 'oreb', 'dreb', 'pf', 'plus_minus',
]


def _parse_num(value: Any) -> float:
    if value is None:
        return 0.0
    text = str(value).strip()
    if text in ('', '-', '--', 'NaN', 'nan'):
        return 0.0
    if ':' in text:
        parts = text.split(':')
        try:
            return float(parts[0]) + float(parts[1]) / 60.0
        except (ValueError, IndexError):
            return 0.0
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def _parse_made_att(value: Any) -> Tuple[float, float]:
    if value is None:
        return 0.0, 0.0
    text = str(value).strip()
    if '-' in text:
        made, att = text.split('-', 1)
        return _parse_num(made), _parse_num(att)
    num = _parse_num(text)
    return num, num


class ESPNBoxscoreCollector:
    SUMMARY_URL = (
        'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary'
    )
    TEAM_BOX_FILENAME = 'espn_team_box.csv'
    PLAYER_BOX_FILENAME = 'espn_player_box.csv'
    METADATA_FILENAME = 'espn_boxscore_meta.json'

    def __init__(
        self,
        raw_dir: Optional[str] = None,
        max_workers: int = 4,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        backoff_factor: float = 2.0,
        timeout: float = 20.0,
    ):
        self.raw_dir = raw_dir or self._resolve_raw_dir()
        self.max_workers = max(1, int(max_workers))
        self.max_retries = max(1, int(max_retries))
        self.retry_delay = retry_delay
        self.backoff_factor = backoff_factor
        self.timeout = timeout

    @staticmethod
    def _resolve_raw_dir() -> str:
        try:
            from config import RAW_DIR
            if os.path.isdir(RAW_DIR):
                return RAW_DIR
        except Exception:
            pass
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(base, 'data', 'raw')
        if os.path.isdir(path):
            return path
        return os.path.join(os.getcwd(), 'data', 'raw')

    @staticmethod
    def _is_cup_championship(payload: Dict[str, Any]) -> bool:
        game_note = str((payload.get('header') or {}).get('gameNote') or '')
        return 'cup championship' in game_note.lower()

    @staticmethod
    def _is_final(payload: Dict[str, Any]) -> bool:
        header = payload.get('header') or {}
        competitions = header.get('competitions') or []
        comp = competitions[0] if competitions else {}
        status = comp.get('status') or {}
        status_type = status.get('type') or {}
        if isinstance(status_type, str):
            status_type = {'name': status_type}
        name = str(status_type.get('name') or '').upper()
        state = str(status_type.get('state') or '').lower()
        return bool(
            status_type.get('completed')
            or state == 'post'
            or name == 'STATUS_FINAL'
        )

    @staticmethod
    def _period_from_payload(payload: Dict[str, Any]) -> int:
        header = payload.get('header') or {}
        competitions = header.get('competitions') or []
        comp = competitions[0] if competitions else {}
        status = comp.get('status') or {}
        period = status.get('period')
        if period is None and isinstance(status.get('type'), dict):
            period = status['type'].get('period')
        if period is None:
            competitors = comp.get('competitors') or []
            if competitors:
                period = len(competitors[0].get('linescores') or [])
        try:
            return int(period)
        except (TypeError, ValueError):
            return 4

    @classmethod
    def parse_summary(
        cls,
        game_id: str,
        payload: Dict[str, Any],
        game_date: str = '',
    ) -> Optional[Dict[str, List[Dict[str, Any]]]]:
        """Parse one ESPN summary payload into team/player box rows."""
        if not isinstance(payload, dict):
            return None
        header = payload.get('header') or {}
        competitions = header.get('competitions') or []
        comp = competitions[0] if competitions else {}
        competitors = comp.get('competitors') or []
        scores: Dict[str, float] = {}
        home_away: Dict[str, Optional[str]] = {}
        for competitor in competitors:
            team = competitor.get('team') or {}
            team_id = str(team.get('id') or competitor.get('id') or '')
            if not team_id:
                continue
            scores[team_id] = _parse_num(competitor.get('score'))
            home_away[team_id] = competitor.get('homeAway')

        period = cls._period_from_payload(payload)
        boxscore = payload.get('boxscore') or {}
        team_rows: List[Dict[str, Any]] = []
        for box_team in boxscore.get('teams') or []:
            team = box_team.get('team') or {}
            team_id = str(team.get('id') or '')
            stat_map = {}
            for stat in box_team.get('statistics') or []:
                if isinstance(stat, dict) and stat.get('name'):
                    stat_map[stat['name']] = stat.get('displayValue')
            fgm, fga = _parse_made_att(
                stat_map.get('fieldGoalsMade-fieldGoalsAttempted')
            )
            fg3m, fg3a = _parse_made_att(
                stat_map.get('threePointFieldGoalsMade-threePointFieldGoalsAttempted')
            )
            ftm, fta = _parse_made_att(
                stat_map.get('freeThrowsMade-freeThrowsAttempted')
            )
            player_tov = _parse_num(stat_map.get('turnovers'))
            team_tov = _parse_num(stat_map.get('teamTurnovers'))
            raw_total_tov = stat_map.get('totalTurnovers')
            if raw_total_tov is None or str(raw_total_tov).strip() in ('', '--'):
                total_tov = player_tov + team_tov
            else:
                total_tov = _parse_num(raw_total_tov)
            team_rows.append({
                'game_id': str(game_id),
                'game_date': str(game_date or ''),
                'team_id': team_id,
                'team_name': team.get('displayName'),
                'team_abbr': team.get('abbreviation'),
                'home_away': home_away.get(team_id) or box_team.get('homeAway'),
                'period': period,
                'points': scores.get(team_id, 0.0),
                'fgm': fgm,
                'fga': fga,
                'fg3m': fg3m,
                'fg3a': fg3a,
                'ftm': ftm,
                'fta': fta,
                'reb': _parse_num(stat_map.get('totalRebounds')),
                'oreb': _parse_num(stat_map.get('offensiveRebounds')),
                'dreb': _parse_num(stat_map.get('defensiveRebounds')),
                'ast': _parse_num(stat_map.get('assists')),
                'stl': _parse_num(stat_map.get('steals')),
                'blk': _parse_num(stat_map.get('blocks')),
                'tov': total_tov,
                'team_tov': team_tov,
                'pf': _parse_num(stat_map.get('fouls')),
            })

        player_rows: List[Dict[str, Any]] = []
        for section in boxscore.get('players') or []:
            team = section.get('team') or {}
            team_id = str(team.get('id') or '')
            team_name = team.get('displayName')
            team_abbr = team.get('abbreviation')
            for block in section.get('statistics') or []:
                names = block.get('names') or []
                index = {str(name): i for i, name in enumerate(names)}
                if not index:
                    continue
                for athlete_row in block.get('athletes') or []:
                    athlete = athlete_row.get('athlete') or {}
                    values = athlete_row.get('stats') or []

                    def value_at(key: str) -> Any:
                        idx = index.get(key)
                        if idx is None or idx >= len(values):
                            return None
                        return values[idx]

                    raw_min = value_at('MIN')
                    minutes = _parse_num(raw_min)
                    min_missing = raw_min is None or str(raw_min).strip() in (
                        '', '-', '--', 'NaN', 'nan'
                    )
                    fgm, fga = _parse_made_att(value_at('FG'))
                    fg3m, fg3a = _parse_made_att(value_at('3PT'))
                    ftm, fta = _parse_made_att(value_at('FT'))
                    player_rows.append({
                        'game_id': str(game_id),
                        'game_date': str(game_date or ''),
                        'team_id': team_id,
                        'team_name': team_name,
                        'team_abbr': team_abbr,
                        'athlete_id': str(athlete.get('id') or ''),
                        'player_name': (
                            athlete.get('displayName')
                            or athlete_row.get('fullName')
                        ),
                        'did_not_play': bool(athlete_row.get('didNotPlay')),
                        'min_missing': min_missing,
                        'active': bool(athlete_row.get('active', True)),
                        'starter': bool(athlete_row.get('starter', False)),
                        'minutes': minutes,
                        'pts': _parse_num(value_at('PTS')),
                        'fgm': fgm,
                        'fga': fga,
                        'fg3m': fg3m,
                        'fg3a': fg3a,
                        'ftm': ftm,
                        'fta': fta,
                        'reb': _parse_num(value_at('REB')),
                        'ast': _parse_num(value_at('AST')),
                        'tov': _parse_num(value_at('TO')),
                        'stl': _parse_num(value_at('STL')),
                        'blk': _parse_num(value_at('BLK')),
                        'oreb': _parse_num(value_at('OREB')),
                        'dreb': _parse_num(value_at('DREB')),
                        'pf': _parse_num(value_at('PF')),
                        'plus_minus': _parse_num(value_at('+/-')),
                    })

        team_ids = {row['team_id'] for row in team_rows}
        player_team_ids = {row['team_id'] for row in player_rows}
        if len(team_rows) != 2 or not player_rows:
            return None
        if not team_ids.issubset(player_team_ids):
            return None
        return {'teams': team_rows, 'players': player_rows}

    def _request_summary(self, game_id: str) -> Optional[Dict[str, Any]]:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                response = requests.get(
                    self.SUMMARY_URL,
                    params={'event': str(game_id)},
                    timeout=self.timeout,
                    headers=headers,
                )
                status = getattr(response, 'status_code', 200)
                if status in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(
                        f'HTTP {status}', response=response
                    )
                response.raise_for_status()
                return response.json()
            except Exception as exc:
                last_error = exc
                response = getattr(exc, 'response', None)
                status = getattr(response, 'status_code', None)
                permanent = (
                    isinstance(status, int)
                    and 400 <= status < 500
                    and status != 429
                )
                if permanent or attempt >= self.max_retries - 1:
                    break
                sleep_time = self.retry_delay * (self.backoff_factor ** attempt)
                time.sleep(sleep_time)
        logger.warning(
            "ESPN boxscore fetch failed for %s after retries: %s",
            game_id, last_error,
        )
        return None

    def _fetch_one(
        self, game_id: str, game_date: str
    ) -> Tuple[str, str, Optional[Dict[str, List[Dict[str, Any]]]]]:
        payload = self._request_summary(game_id)
        if payload is None:
            return 'failed', game_id, None
        if self._is_cup_championship(payload):
            return 'excluded', game_id, None
        if not self._is_final(payload):
            return 'not_final', game_id, None
        parsed = self.parse_summary(game_id, payload, game_date)
        if parsed is None:
            return 'failed', game_id, None
        return 'ok', game_id, parsed

    def _load_schedule(
        self, schedule_df: Optional[pd.DataFrame] = None
    ) -> List[Tuple[str, str]]:
        if schedule_df is None:
            path = os.path.join(self.raw_dir, 'espn_recent_games.csv')
            if not os.path.exists(path):
                return []
            try:
                schedule_df = pd.read_csv(path, dtype={'game_id': str})
            except Exception as exc:
                logger.warning("Could not read schedule cache %s: %s", path, exc)
                return []
        if schedule_df is None or schedule_df.empty:
            return []
        df = schedule_df.copy()
        if 'game_id' not in df.columns or 'status' not in df.columns:
            return []
        status = df['status'].astype(str).str.upper()
        # Include live rows too: the schedule snapshot can lag behind the
        # summary status. _is_final() rejects anything not actually final.
        mask = status.str.contains('FINAL|IN_PROGRESS|HALFTIME|END_PERIOD')
        if 'season_type' in df.columns:
            season_type = pd.to_numeric(df['season_type'], errors='coerce')
            mask &= (season_type == 2)
        df = df[mask].drop_duplicates(subset=['game_id'])
        games: List[Tuple[str, str]] = []
        for _, row in df.iterrows():
            game_date = row.get('date', '')
            if pd.isna(game_date):
                game_date = ''
            games.append((str(row['game_id']), str(game_date)))
        return games

    @staticmethod
    def _load_existing(path: str, columns: List[str]) -> pd.DataFrame:
        if not os.path.exists(path):
            return pd.DataFrame(columns=columns)
        try:
            df = pd.read_csv(path, dtype={'game_id': str})
        except Exception as exc:
            raise RuntimeError(f"Unreadable boxscore cache {path}: {exc}") from exc
        for column in columns:
            if column not in df.columns:
                df[column] = None
        if 'game_id' in df.columns:
            df['game_id'] = df['game_id'].astype(str)
        if 'game_date' in df.columns:
            df['game_date'] = df['game_date'].fillna('').astype(str)
        return df[columns].copy()

    def update(
        self, schedule_df: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """Fetch final regular-season games missing from the local cache."""
        os.makedirs(self.raw_dir, exist_ok=True)
        team_path = os.path.join(self.raw_dir, self.TEAM_BOX_FILENAME)
        player_path = os.path.join(self.raw_dir, self.PLAYER_BOX_FILENAME)
        team_df = self._load_existing(team_path, TEAM_COLUMNS)
        player_df = self._load_existing(player_path, PLAYER_COLUMNS)

        schedule = self._load_schedule(schedule_df)
        existing_ids = (
            set(team_df['game_id'].astype(str))
            & set(player_df['game_id'].astype(str))
        )
        pending = [
            (game_id, game_date)
            for game_id, game_date in schedule
            if game_id not in existing_ids
        ]
        summary: Dict[str, Any] = {
            'scheduled_final': len(schedule),
            'existing_games': len(existing_ids),
            'pending_games': len(pending),
            'fetched_games': 0,
            'failed_games': 0,
            'not_final_games': 0,
            'excluded_games': 0,
            'updated': False,
        }
        if not pending:
            return summary

        outcomes: List[Tuple[str, str, Optional[Dict[str, List[Dict[str, Any]]]]]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._fetch_one, game_id, game_date): game_id
                for game_id, game_date in pending
            }
            for future in as_completed(futures):
                game_id = futures[future]
                try:
                    outcomes.append(future.result())
                except Exception as exc:
                    logger.warning(
                        "ESPN boxscore worker failed for %s: %s", game_id, exc
                    )
                    outcomes.append(('failed', game_id, None))

        new_team_rows: List[Dict[str, Any]] = []
        new_player_rows: List[Dict[str, Any]] = []
        fetched_ids = set()
        for status, game_id, parsed in outcomes:
            if status == 'ok' and parsed is not None:
                fetched_ids.add(str(game_id))
                new_team_rows.extend(parsed['teams'])
                new_player_rows.extend(parsed['players'])
                summary['fetched_games'] += 1
            elif status == 'excluded':
                summary['excluded_games'] += 1
            elif status == 'not_final':
                summary['not_final_games'] += 1
            else:
                summary['failed_games'] += 1

        if not fetched_ids or not new_team_rows or not new_player_rows:
            return summary

        team_df = team_df[
            ~team_df['game_id'].astype(str).isin(fetched_ids)
        ]
        player_df = player_df[
            ~player_df['game_id'].astype(str).isin(fetched_ids)
        ]
        team_df = pd.concat(
            [team_df, pd.DataFrame(new_team_rows, columns=TEAM_COLUMNS)],
            ignore_index=True,
        )
        player_df = pd.concat(
            [player_df, pd.DataFrame(new_player_rows, columns=PLAYER_COLUMNS)],
            ignore_index=True,
        )
        team_df = team_df.drop_duplicates(
            subset=['game_id', 'team_id'], keep='last'
        ).sort_values(
            ['game_date', 'game_id', 'team_id'], kind='mergesort'
        ).reset_index(drop=True)
        player_df = player_df.drop_duplicates(
            subset=['game_id', 'team_id', 'athlete_id'], keep='last'
        ).sort_values(
            ['game_date', 'game_id', 'team_id', 'athlete_id'], kind='mergesort'
        ).reset_index(drop=True)

        team_tmp = team_path + '.tmp'
        player_tmp = player_path + '.tmp'
        try:
            team_df.to_csv(team_tmp, index=False)
            player_df.to_csv(player_tmp, index=False)
            os.replace(team_tmp, team_path)
            os.replace(player_tmp, player_path)
        finally:
            for tmp_path in (team_tmp, player_tmp):
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        snapshot_at = datetime.now(timezone.utc)
        record_snapshots(
            [self.TEAM_BOX_FILENAME, self.PLAYER_BOX_FILENAME],
            snapshot_at=snapshot_at,
            raw_dir=self.raw_dir,
            metadata_filename=self.METADATA_FILENAME,
        )
        summary.update({
            'updated': True,
            'fetched_games': len(fetched_ids),
            'total_games': int(team_df['game_id'].nunique()),
            'total_team_rows': len(team_df),
            'total_player_rows': len(player_df),
        })
        return summary
