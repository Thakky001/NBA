import os
import time
import logging
from typing import Optional, Dict, Any, List
import pandas as pd

from processing.snapshot_metadata import record_snapshots

logger = logging.getLogger(__name__)


class AdvancedStatsCollector:
    """Collects NBA advanced stats via nba_api with retry logic and local cache fallback."""

    LEAGUE_ID = '00'

    def __init__(self, season: Optional[str] = None, max_retries: int = 3, retry_delay: float = 0.1, backoff_factor: float = 2.0):
        from config import NBA_API_SEASON
        self.season = season or NBA_API_SEASON
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.backoff_factor = backoff_factor
        try:
            from nba_api.stats.library.http import NBAStatsHTTP
        except ImportError:
            logger.warning("nba_api not installed. Run: pip install nba_api")

    EXPECTED_SCHEMAS = {
        'nba_api_base.csv': ['TEAM_ID', 'TEAM_NAME', 'GP', 'W', 'L', 'W_PCT', 'MIN', 'FGM', 'FGA', 'FG_PCT', 'FG3M', 'FG3A', 'FG3_PCT', 'FTM', 'FTA', 'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'TOV', 'STL', 'BLK', 'BLKA', 'PF', 'PFD', 'PTS', 'PLUS_MINUS'],
        'nba_api_advanced.csv': ['TEAM_ID', 'TEAM_NAME', 'GP', 'W', 'L', 'W_PCT', 'MIN', 'E_OFF_RATING', 'OFF_RATING', 'E_DEF_RATING', 'DEF_RATING', 'E_NET_RATING', 'NET_RATING', 'AST_PCT', 'AST_TO', 'AST_RATIO', 'OREB_PCT', 'DREB_PCT', 'REB_PCT', 'TM_TOV_PCT', 'EFG_PCT', 'TS_PCT', 'E_PACE', 'PACE', 'PACE_PER40', 'POSS', 'PIE'],
        'nba_api_four_factors.csv': ['TEAM_ID', 'TEAM_NAME', 'GP', 'W', 'L', 'W_PCT', 'MIN', 'EFG_PCT', 'FTA_RATE', 'TM_TOV_PCT', 'OREB_PCT', 'OPP_EFG_PCT', 'OPP_FTA_RATE', 'OPP_TOV_PCT', 'OPP_OREB_PCT'],
        'draft_history.csv': ['PERSON_ID', 'PLAYER_NAME', 'SEASON', 'ROUND_NUMBER', 'ROUND_PICK', 'OVERALL_PICK'],
        'nba_api_draft_history.csv': ['PERSON_ID', 'PLAYER_NAME', 'SEASON', 'ROUND_NUMBER', 'ROUND_PICK', 'OVERALL_PICK'],
        'nba_api_players.csv': ['PLAYER_ID', 'PLAYER_NAME', 'NICKNAME', 'TEAM_ID', 'TEAM_ABBREVIATION', 'AGE', 'GP', 'W', 'L', 'W_PCT', 'MIN', 'FGM', 'FGA', 'FG_PCT', 'FG3M', 'FG3A', 'FG3_PCT', 'FTM', 'FTA', 'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'TOV', 'STL', 'BLK', 'BLKA', 'PF', 'PFD', 'PTS', 'PLUS_MINUS'],
        'nba_api_game_logs.csv': ['SEASON_ID', 'TEAM_ID', 'TEAM_ABBREVIATION', 'TEAM_NAME', 'GAME_ID', 'GAME_DATE', 'MATCHUP', 'WL', 'MIN', 'PTS'],
    }

    @staticmethod
    def _to_us_slate_date(value):
        """Map an ESPN UTC timestamp or date-only value to a US slate date."""
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        text = str(value).strip()
        if len(text) == 10:
            ts = pd.to_datetime(text, errors='coerce')
            return ts.date() if pd.notna(ts) else None
        ts = pd.to_datetime(value, utc=True, errors='coerce')
        if pd.isna(ts):
            return None
        return (ts - pd.Timedelta(hours=8)).date()

    def _resolve_raw_dir(self) -> str:
        """Resolve path to data/raw directory."""
        try:
            from config import RAW_DIR
            if os.path.isdir(RAW_DIR):
                return RAW_DIR
        except Exception:
            pass
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        raw_path = os.path.join(base, 'data', 'raw')
        if os.path.isdir(raw_path):
            return raw_path
        cwd_raw = os.path.join(os.getcwd(), 'data', 'raw')
        return cwd_raw

    def _load_fallback_csv(self, filename: str, expected_cols: Optional[List[str]] = None) -> pd.DataFrame:
        """Load fallback CSV from data/raw/ directory with schema coercion and corruption tolerance."""
        if expected_cols is None:
            expected_cols = self.EXPECTED_SCHEMAS.get(filename)
        raw_dir = self._resolve_raw_dir()
        path = os.path.join(raw_dir, filename)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path, on_bad_lines='skip')
                if expected_cols:
                    for col in expected_cols:
                        if col not in df.columns:
                            df[col] = None
                df.attrs['data_source'] = 'fallback_cache'
                df.attrs['source_path'] = path
                logger.warning(
                    f"API request failed; activating fallback data from {path} ({len(df)} rows)"
                )
                return df
            except Exception as e:
                logger.error(f"Failed to read fallback CSV {path}: {e}")
        else:
            logger.warning(f"Fallback CSV {path} not found.")
        empty = pd.DataFrame(columns=expected_cols if expected_cols else None)
        empty.attrs['data_source'] = 'missing'
        return empty

    def _retry_call(self, func, *args, **kwargs):
        """Execute a callable with retry logic and exponential backoff."""
        last_error = None
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_error = e
                logger.warning(
                    f"Attempt {attempt + 1}/{self.max_retries} failed for API call: {e}"
                )
                if attempt < self.max_retries - 1:
                    sleep_time = self.retry_delay * (self.backoff_factor ** attempt)
                    if hasattr(e, 'response') and e.response is not None:
                        retry_after = e.response.headers.get('Retry-After')
                        if retry_after:
                            try:
                                sleep_time = max(float(retry_after), sleep_time)
                            except (ValueError, TypeError):
                                pass
                    time.sleep(sleep_time)
        logger.warning(f"All {self.max_retries} attempts failed for API call: {last_error}")
        return None

    def get_team_stats_base(self) -> pd.DataFrame:
        """Get base team stats (PTS, REB, AST, FG%, etc.)."""
        logger.info(f"Fetching base team stats for {self.season}")
        def _fetch():
            from nba_api.stats.endpoints import leaguedashteamstats
            result = leaguedashteamstats.LeagueDashTeamStats(
                league_id_nullable=self.LEAGUE_ID,
                season=self.season,
                season_type_all_star='Regular Season'
            )
            frames = result.get_data_frames()
            return frames[0] if frames else pd.DataFrame()

        try:
            df = self._retry_call(_fetch)
            if df is not None and not df.empty:
                logger.info(f"Got base stats for {len(df)} teams")
                df.attrs['data_source'] = 'nba_api'
                return df
        except Exception as e:
            logger.warning(f"Unexpected error fetching base team stats: {e}")

        return self._load_fallback_csv('nba_api_base.csv')

    def get_team_stats_advanced(self) -> pd.DataFrame:
        """Get advanced team stats (Pace, ORtg, DRtg, Net Rating, eFG%, TS%).
        Key method for O/U and Spread analysis.
        """
        logger.info(f"Fetching advanced team stats for {self.season}")
        def _fetch():
            from nba_api.stats.endpoints import leaguedashteamstats
            result = leaguedashteamstats.LeagueDashTeamStats(
                league_id_nullable=self.LEAGUE_ID,
                season=self.season,
                season_type_all_star='Regular Season',
                measure_type_detailed_defense='Advanced'
            )
            frames = result.get_data_frames()
            return frames[0] if frames else pd.DataFrame()

        try:
            df = self._retry_call(_fetch)
            if df is not None and not df.empty:
                logger.info(f"Got advanced stats for {len(df)} teams")
                df.attrs['data_source'] = 'nba_api'
                return df
        except Exception as e:
            logger.warning(f"Unexpected error fetching advanced team stats: {e}")

        return self._load_fallback_csv('nba_api_advanced.csv')

    def get_team_four_factors(self) -> pd.DataFrame:
        """Get Four Factors stats (eFG%, TOV%, ORB%, FTr).
        The Four Factors are key predictors of winning/scoring.
        """
        logger.info(f"Fetching four factors for {self.season}")
        def _fetch():
            from nba_api.stats.endpoints import leaguedashteamstats
            result = leaguedashteamstats.LeagueDashTeamStats(
                league_id_nullable=self.LEAGUE_ID,
                season=self.season,
                season_type_all_star='Regular Season',
                measure_type_detailed_defense='Four Factors'
            )
            frames = result.get_data_frames()
            return frames[0] if frames else pd.DataFrame()

        try:
            df = self._retry_call(_fetch)
            if df is not None and not df.empty:
                logger.info(f"Got four factors for {len(df)} teams")
                df.attrs['data_source'] = 'nba_api'
                return df
        except Exception as e:
            logger.warning(f"Unexpected error fetching four factors: {e}")

        return self._load_fallback_csv('nba_api_four_factors.csv')

    def fetch_draft_history(self, num_years: int = 2) -> pd.DataFrame:
        """Fetch recent draft history to evaluate rookies."""
        logger.info("Fetching Draft History for Rookie evaluation...")
        def _fetch():
            from nba_api.stats.endpoints import drafthistory
            from config import STATS_HEADERS, NBA_API_SEASON
            season_year = int(NBA_API_SEASON.split('-')[0])
            dh = drafthistory.DraftHistory(
                headers=STATS_HEADERS,
                timeout=15
            )
            frames = dh.get_data_frames()
            if not frames:
                return pd.DataFrame()
            df_live = frames[0]
            recent_years = [str(season_year - i) for i in range(num_years)]
            if 'SEASON' in df_live.columns:
                df_live = df_live[df_live['SEASON'].astype(str).isin(recent_years)].copy()
            cols = ['PERSON_ID', 'PLAYER_NAME', 'SEASON', 'ROUND_NUMBER', 'ROUND_PICK', 'OVERALL_PICK']
            avail_cols = [c for c in cols if c in df_live.columns]
            return df_live[avail_cols]

        try:
            df = self._retry_call(_fetch)
            if df is not None and not df.empty:
                df.attrs['data_source'] = 'nba_api'
                return df
        except Exception as e:
            is_timeout = isinstance(e, TimeoutError) or 'timeout' in str(e).lower()
            if is_timeout:
                logger.warning(
                    f"HEALTH draft_history timeout (non-fatal): {e}; "
                    "falling back to cached draft history"
                )
            else:
                logger.warning(f"Unexpected error fetching draft history: {e}")

        # Try draft_history.csv, then nba_api_draft_history.csv
        cached = self._load_fallback_csv('draft_history.csv')
        if cached.empty:
            cached = self._load_fallback_csv('nba_api_draft_history.csv')
        if cached.empty:
            logger.warning(
                "HEALTH draft_history unavailable: live fetch failed and no "
                "cached rows found; optional dataset skipped"
            )
        else:
            logger.warning(
                "HEALTH draft_history using cached fallback (%d rows from %s)",
                len(cached), cached.attrs.get('source_path', 'cache'),
            )
        return cached

    def get_player_stats(self) -> pd.DataFrame:
        """Get player-level stats for the season."""
        logger.info(f"Fetching player stats for {self.season}")
        def _fetch():
            from nba_api.stats.endpoints import leaguedashplayerstats
            result = leaguedashplayerstats.LeagueDashPlayerStats(
                league_id_nullable=self.LEAGUE_ID,
                season=self.season,
                season_type_all_star='Regular Season'
            )
            frames = result.get_data_frames()
            return frames[0] if frames else pd.DataFrame()

        try:
            df = self._retry_call(_fetch)
            if df is not None and not df.empty:
                logger.info(f"Got stats for {len(df)} players")
                df.attrs['data_source'] = 'nba_api'
                return df
        except Exception as e:
            logger.warning(f"Unexpected error fetching player stats: {e}")

        return self._load_fallback_csv('nba_api_players.csv')

    def get_game_logs(self, player_or_team: str = 'T') -> pd.DataFrame:
        """Get game-by-game logs for the season.
        Args:
            player_or_team: 'P' for player logs, 'T' for team logs
        """
        logger.info(f"Fetching {'team' if player_or_team == 'T' else 'player'} game logs for {self.season}")
        def _fetch():
            from nba_api.stats.endpoints import leaguegamelog
            result = leaguegamelog.LeagueGameLog(
                season=self.season,
                season_type_all_star='Regular Season',
                player_or_team_abbreviation=player_or_team
            )
            frames = result.get_data_frames()
            return frames[0] if frames else pd.DataFrame()

        try:
            df = self._retry_call(_fetch)
            if df is not None and not df.empty:
                logger.info(f"Got {len(df)} game log entries")
                df.attrs['data_source'] = 'nba_api'
                return df
        except Exception as e:
            logger.warning(f"Unexpected error fetching game logs: {e}")

        cached = self._load_fallback_csv('nba_api_game_logs.csv')
        cached.attrs['data_source'] = 'fallback_cache'
        # Supplement stale cached game logs from ESPN recent games. Both sides
        # are compared as US slate dates: cached GAME_DATE is date-only while
        # ESPN's date is a UTC tip-off timestamp (e.g. Dec 24 00:30Z = US Dec 23).
        try:
            espn_cache = self._load_fallback_csv('espn_recent_games.csv')
            if not espn_cache.empty and 'date' in espn_cache.columns:
                espn_clean = espn_cache.copy()
                if 'home_score' in espn_clean.columns and 'away_score' in espn_clean.columns:
                    hs = pd.to_numeric(espn_clean['home_score'], errors='coerce')
                    away_s = pd.to_numeric(espn_clean['away_score'], errors='coerce')
                    espn_clean = espn_clean[(hs > 0) | (away_s > 0)].copy()
                if 'status' in espn_clean.columns:
                    status = espn_clean['status'].astype(str).str.upper().str.strip()
                    has_status = espn_clean['status'].notna() & (status != '')
                    espn_clean = espn_clean[
                        status.str.contains('FINAL', na=False) | ~has_status
                    ].copy()
                espn_clean['_slate_date'] = espn_clean['date'].apply(
                    self._to_us_slate_date
                )
                espn_clean = espn_clean[espn_clean['_slate_date'].notna()].copy()

                cached_dates = (
                    pd.to_datetime(cached['GAME_DATE'], errors='coerce').dt.date
                    if not cached.empty and 'GAME_DATE' in cached.columns
                    else pd.Series([], dtype=object)
                )
                cached_max_slate = cached_dates.dropna().max() if len(cached_dates) else None
                espn_max_slate = (
                    max(espn_clean['_slate_date'])
                    if not espn_clean.empty
                    else None
                )

                needs_supplement = (
                    cached.empty
                    or cached_max_slate is None
                    or (
                        espn_max_slate is not None
                        and (espn_max_slate - cached_max_slate).days >= 2
                    )
                )
                if needs_supplement and not espn_clean.empty:
                    logger.warning(
                        f"nba_api_game_logs.csv is stale (latest: {cached_max_slate}). "
                        f"ESPN recent games is fresher (latest slate: {espn_max_slate}). "
                        "Supplementing with ESPN data."
                    )
                    if cached_max_slate is not None:
                        new_games = espn_clean[
                            espn_clean['_slate_date'] > cached_max_slate
                        ]
                    else:
                        new_games = espn_clean
                    if 'GAME_ID' in cached.columns and not cached.empty:
                        cached_ids = set(cached['GAME_ID'].astype(str))
                        new_games = new_games[
                            ~new_games['game_id'].astype(str).isin(cached_ids)
                        ]
                    if 'game_id' in new_games.columns:
                        new_games = new_games.drop_duplicates(subset=['game_id'])

                    supplemental_rows = []
                    for _, row in new_games.iterrows():
                        gid = str(row.get('game_id', ''))
                        # GAME_DATE must be the US slate date, not the UTC date.
                        gdate = row['_slate_date'].isoformat()
                        h_team = str(row.get('home_team', ''))
                        a_team = str(row.get('away_team', ''))
                        try:
                            h_score = float(row.get('home_score', 0))
                            a_score = float(row.get('away_score', 0))
                        except (ValueError, TypeError):
                            continue
                        if h_score <= 0 and a_score <= 0:
                            continue

                        # Home row
                        h_wl = 'W' if h_score > a_score else ('L' if h_score < a_score else 'T')
                        supplemental_rows.append({
                            'GAME_ID': gid,
                            'GAME_DATE': gdate,
                            'TEAM_NAME': h_team,
                            'MATCHUP': f"{h_team} vs. {a_team}",
                            'WL': h_wl,
                            'PTS': h_score,
                            'PLUS_MINUS': h_score - a_score
                        })
                        # Away row
                        a_wl = 'W' if a_score > h_score else ('L' if a_score < h_score else 'T')
                        supplemental_rows.append({
                            'GAME_ID': gid,
                            'GAME_DATE': gdate,
                            'TEAM_NAME': a_team,
                            'MATCHUP': f"{a_team} @ {h_team}",
                            'WL': a_wl,
                            'PTS': a_score,
                            'PLUS_MINUS': a_score - h_score
                        })

                    if supplemental_rows:
                        supp_df = pd.DataFrame(supplemental_rows)
                        cached = pd.concat([cached, supp_df], ignore_index=True)
                        if 'GAME_ID' in cached.columns and 'TEAM_NAME' in cached.columns:
                            cached = cached.drop_duplicates(
                                subset=['GAME_ID', 'TEAM_NAME'], keep='last'
                            ).reset_index(drop=True)
                        cached.attrs['data_source'] = 'fallback_cache+espn_supplement'
                        logger.info(f"Successfully supplemented {len(supplemental_rows) // 2} finished games from ESPN into game logs.")
        except Exception as ex:
            logger.warning(f"Error checking fallback freshness: {ex}")

        return cached

    def get_all_advanced_data(self) -> dict:
        """Fetch all advanced datasets with delays between requests.
        Returns dict with keys: 'base', 'advanced', 'four_factors', 'players', 'game_logs', 'draft_history'
        """
        data = {}
        data['base'] = self.get_team_stats_base()
        time.sleep(0.1)

        data['advanced'] = self.get_team_stats_advanced()
        time.sleep(0.1)

        data['four_factors'] = self.get_team_four_factors()
        time.sleep(0.1)

        data['players'] = self.get_player_stats()
        time.sleep(0.1)

        data['game_logs'] = self.get_game_logs('T')
        time.sleep(0.1)

        data['draft_history'] = self.fetch_draft_history()
        return data

    def save_raw_data(self, output_dir: str = None):
        """Download and save all advanced stats to disk.

        Cached fallback data is never written back: doing so would refresh the
        file mtime and make old stats look freshly collected. If any dataset
        could not be fetched from nba_api, raise after leaving that cached file
        untouched.
        """
        if output_dir is None:
            output_dir = self._resolve_raw_dir()
        os.makedirs(output_dir, exist_ok=True)

        data = self.get_all_advanced_data()
        # Draft history is a yearly reference snapshot (rookie evaluation) and
        # its nba_api endpoint is routinely slow/unreachable. Failing the whole
        # refresh over it would block game/player freshness updates, so it is
        # left untouched with a warning instead of raising. Every live dataset
        # still fails the refresh when it falls back to stale cache.
        optional_datasets = {'draft_history'}
        failures = []
        saved_files = []
        for name, df in data.items():
            fname = f'draft_history.csv' if name == 'draft_history' else f'nba_api_{name}.csv'
            if df is None or df.empty:
                if name in optional_datasets:
                    logger.warning(
                        f"No fresh data for optional {name}; leaving {fname} untouched"
                    )
                    continue
                failures.append(f"{name} (empty)")
                logger.warning(f"No fresh data for {name}; leaving {fname} untouched")
                continue
            source = (df.attrs or {}).get('data_source')
            if source in ('fallback_cache', 'fallback_cache+espn_supplement', 'missing'):
                if name in optional_datasets:
                    logger.warning(
                        f"Optional {name} fell back to {source}; leaving {fname} untouched"
                    )
                    continue
                failures.append(f"{name} ({source})")
                logger.warning(f"Refusing to save fallback data for {name}; leaving {fname} untouched")
                continue
            path = os.path.join(output_dir, fname)
            try:
                df.to_csv(path, index=False)
                logger.info(f"Saved {name} to {path} ({len(df)} rows)")
                saved_files.append(fname)
            except Exception as e:
                failures.append(f"{name} (write failed: {e})")
                logger.error(f"Failed to save {name} to {path}: {e}")

        # The committed timestamp is the honest freshness source: git checkout
        # resets filesystem mtimes, so downstream freshness gates must read
        # this sidecar instead of trusting file mtime.
        if saved_files:
            try:
                record_snapshots(saved_files, raw_dir=output_dir)
            except Exception as e:
                failures.append(f"snapshot metadata ({e})")
                logger.error(f"Failed to write snapshot metadata in {output_dir}: {e}")

        if failures:
            raise RuntimeError(
                "Advanced stats refresh did not update from nba_api for: "
                + ", ".join(failures)
                + ". Cached files for failed datasets were left untouched."
            )
