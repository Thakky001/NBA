import pandas as pd
import numpy as np
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)

class DataMerger:
    """Merges data from multiple sources (ESPN, SDV, nba_api) into unified DataFrames."""
    
    def __init__(self):
        # Initialized for backward compatibility
        self.team_mapping = {}
    
    def merge_game_data(self, espn_games: pd.DataFrame, sdv_games: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Merge ESPN scoreboard data with SDV historical data.
        Standardizes column names and combines sources.
        Priority: ESPN for recent data + odds, SDV for historical depth.
        """
        logger.info("Merging game data from available sources...")
        
        def standardize_game_df(df: pd.DataFrame, source: str) -> pd.DataFrame:
            if df is None or df.empty:
                return pd.DataFrame()
                
            df_std = df.copy()

            # Handle team-level box score (e.g. sdv_team_box: 2 rows per game with MATCHUP)
            matchup_col = None
            for col in df_std.columns:
                if str(col).lower() in ['matchup']:
                    matchup_col = col
                    break

            if matchup_col and 'home_team' not in [str(c).lower() for c in df_std.columns]:
                # Find game_id column
                gid_col = next((c for c in df_std.columns if str(c).lower() in ['game_id', 'gameid']), None)
                if gid_col:
                    h_rows = df_std[df_std[matchup_col].astype(str).str.contains('vs.', case=False, na=False)].copy()
                    a_rows = df_std[df_std[matchup_col].astype(str).str.contains('@', case=False, na=False)].copy()
                    if not h_rows.empty and not a_rows.empty:
                        m_box = pd.merge(h_rows, a_rows, on=gid_col, suffixes=('_h', '_a'))
                        # Pick paired fields by exact column name. Substring matching
                        # would let ``'team_a'`` match ``TEAM_ABBREVIATION_h`` and
                        # copy the home team into the away slot.
                        def _pick_col(candidates):
                            lowered = {str(c).lower(): c for c in m_box.columns}
                            for candidate in candidates:
                                if candidate in lowered:
                                    return lowered[candidate]
                            return None

                        date_col_h = _pick_col(('game_date_h', 'date_h', 'game_date', 'date')) or next(
                            (c for c in m_box.columns if str(c).lower().endswith('_h')
                             and ('game_date' in str(c).lower() or 'date' in str(c).lower())),
                            None,
                        )
                        team_col_h = _pick_col((
                            'team_name_h', 'team_h', 'home_team', 'home_team_h',
                        ))
                        team_col_a = _pick_col((
                            'team_name_a', 'team_a', 'away_team', 'away_team_a',
                        ))
                        pts_col_h = _pick_col(('pts_h', 'home_score', 'home_score_h'))
                        pts_col_a = _pick_col(('pts_a', 'away_score', 'away_score_a'))
                        
                        df_std = pd.DataFrame({
                            'game_id': m_box[gid_col].astype(str),
                            'date': m_box[date_col_h] if date_col_h else None,
                            'home_team': m_box[team_col_h] if team_col_h else None,
                            'away_team': m_box[team_col_a] if team_col_a else None,
                            'home_score': m_box[pts_col_h] if pts_col_h else None,
                            'away_score': m_box[pts_col_a] if pts_col_a else None,
                        })
            
            # Map columns to standard format
            col_mapping = {}
            for col in df_std.columns:
                lower_col = str(col).lower()
                if lower_col in ['game_id', 'id', 'gameid']: col_mapping[col] = 'game_id'
                elif lower_col in ['date', 'gamedate', 'game_date']: col_mapping[col] = 'date'
                elif lower_col in ['season', 'year']: col_mapping[col] = 'season'
                elif lower_col in ['home_team', 'home', 'hometeam']: col_mapping[col] = 'home_team'
                elif lower_col in ['away_team', 'away', 'visitor', 'awayteam']: col_mapping[col] = 'away_team'
                elif lower_col in ['home_score', 'homescore', 'home_pts']: col_mapping[col] = 'home_score'
                elif lower_col in ['away_score', 'awayscore', 'away_pts']: col_mapping[col] = 'away_score'
                elif lower_col in ['spread', 'line']: col_mapping[col] = 'spread'
                elif lower_col in ['over_under', 'ou', 'total']: col_mapping[col] = 'over_under'
                elif lower_col in ['home_ml', 'homemoneyline']: col_mapping[col] = 'home_ml'
                elif lower_col in ['away_ml', 'awaymoneyline']: col_mapping[col] = 'away_ml'
                elif lower_col in ['venue', 'location', 'arena']: col_mapping[col] = 'venue'
                elif lower_col in ['season_type', 'seasontype']: col_mapping[col] = 'season_type'
                
            df_std.rename(columns=col_mapping, inplace=True)
            
            required_cols = ['game_id', 'date', 'home_team', 'away_team', 'home_score', 'away_score']
            for col in required_cols:
                if col not in df_std.columns:
                    df_std[col] = None
                    
            # Normalize team names
            if 'home_team' in df_std.columns:
                df_std['home_team'] = df_std['home_team'].apply(self.normalize_team_name)
            if 'away_team' in df_std.columns:
                df_std['away_team'] = df_std['away_team'].apply(self.normalize_team_name)
                
            # Add computed columns if possible
            try:
                df_std['home_score'] = pd.to_numeric(df_std['home_score'])
                df_std['away_score'] = pd.to_numeric(df_std['away_score'])
                df_std['total_points'] = df_std['home_score'] + df_std['away_score']
                df_std['point_diff'] = df_std['home_score'] - df_std['away_score']
            except Exception:
                pass
                
            df_std['source'] = source
            return df_std
            
        std_espn = standardize_game_df(espn_games, 'espn')
        std_sdv = standardize_game_df(sdv_games, 'sdv')
        
        if std_espn.empty and std_sdv.empty:
            return pd.DataFrame()
        elif std_sdv.empty:
            combined = std_espn
        elif std_espn.empty:
            combined = std_sdv
        else:
            combined = pd.concat([std_espn, std_sdv], ignore_index=True)
            
        if 'game_id' in combined.columns:
            mask = combined['game_id'].notna()
            deduped = combined[mask].drop_duplicates(subset=['game_id'], keep='first')
            combined = pd.concat([deduped, combined[~mask]], ignore_index=True)
        else:
            combined.drop_duplicates(subset=['date', 'home_team', 'away_team'], keep='first', inplace=True)
        
        expected_cols = [
            'game_id', 'date', 'season', 'home_team', 'away_team', 'home_score', 
            'away_score', 'total_points', 'point_diff', 'spread', 'over_under',
            'home_ml', 'away_ml', 'venue', 'season_type'
        ]
        
        for col in expected_cols:
            if col not in combined.columns:
                combined[col] = None
                
        # Filter out preseason (1) and postseason/playoff (3) games to ensure only regular season form
        if 'season_type' in combined.columns:
            combined = combined[~combined['season_type'].isin([1, 1.0, '1', '1.0', 3, 3.0, '3', '3.0'])].copy()

        # Exclude in-progress, halftime, scheduled, postponed, or canceled games from historical training / form
        if 'status' in combined.columns:
            non_final_mask = combined['status'].astype(str).str.upper().str.contains(
                r'IN_PROGRESS|HALFTIME|SCHEDULED|POSTPONED|CANCELED', regex=True, na=False
            )
            combined = combined[~non_final_mask].copy()

        # Completed games must have valid scores (> 0 for both teams)
        if 'home_score' in combined.columns and 'away_score' in combined.columns:
            h_s = pd.to_numeric(combined['home_score'], errors='coerce')
            a_s = pd.to_numeric(combined['away_score'], errors='coerce')
            valid_scores = (h_s.notna()) & (a_s.notna()) & (h_s > 0) & (a_s > 0)
            combined = combined[valid_scores].copy()
                
        return combined[expected_cols]
    
    def merge_team_stats(self, espn_standings: pd.DataFrame, 
                         nba_api_advanced: Optional[pd.DataFrame] = None,
                         nba_api_four_factors: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Merge team standings with advanced stats into one comprehensive team profile."""
        logger.info("Merging team stats from available sources...")
        
        def standardize_team_col(df: pd.DataFrame) -> pd.DataFrame:
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.copy()
            for col in df.columns:
                if str(col).lower() in ['team', 'team_name', 'teamname']:
                    df.rename(columns={col: 'team'}, inplace=True)
                    df['team'] = df['team'].apply(self.normalize_team_name)
                    break
            return df
            
        std_espn = standardize_team_col(espn_standings)
        std_adv = standardize_team_col(nba_api_advanced)
        std_ff = standardize_team_col(nba_api_four_factors)
        
        result = std_espn if not std_espn.empty else pd.DataFrame(columns=['team'])
        
        if not std_adv.empty:
            if 'team' in result.columns and 'team' in std_adv.columns:
                result = pd.merge(result, std_adv, on='team', how='outer', suffixes=('', '_adv'))
        
        if not std_ff.empty:
            if 'team' in result.columns and 'team' in std_ff.columns:
                result = pd.merge(result, std_ff, on='team', how='outer', suffixes=('', '_ff'))
                
        # Remap standard columns if they have different names in the source
        col_mapping = {}
        for col in result.columns:
            lower_col = str(col).lower()
            if lower_col in ['w', 'win', 'wins']: col_mapping[col] = 'wins'
            elif lower_col in ['l', 'loss', 'losses']: col_mapping[col] = 'losses'
            elif lower_col in ['pct', 'win_pct', 'winpct']: col_mapping[col] = 'win_pct'
            elif lower_col in ['pace', 'e_pace']: col_mapping[col] = 'pace'
            elif lower_col in ['off_rtg', 'off_rating', 'ortg']: col_mapping[col] = 'off_rating'
            elif lower_col in ['def_rtg', 'def_rating', 'drtg']: col_mapping[col] = 'def_rating'
            elif lower_col in ['net_rtg', 'net_rating', 'nrtg']: col_mapping[col] = 'net_rating'
            elif lower_col in ['efg_pct', 'efg']: col_mapping[col] = 'efg_pct'
            elif lower_col in ['ts_pct', 'ts']: col_mapping[col] = 'ts_pct'
            elif lower_col in ['tov_pct', 'tm_tov_pct']: col_mapping[col] = 'tov_pct'
            elif lower_col in ['orb_pct', 'oreb_pct']: col_mapping[col] = 'orb_pct'
            elif lower_col in ['ft_rate', 'ftr', 'fta_rate']: col_mapping[col] = 'ft_rate'
            elif lower_col in ['pts_for', 'points_for', 'pf']: col_mapping[col] = 'points_for'
            elif lower_col in ['pts_against', 'points_against', 'pa']: col_mapping[col] = 'points_against'
            
        result.rename(columns=col_mapping, inplace=True)
        result = result.loc[:, ~result.columns.duplicated()]
        
        expected_cols = [
            'team', 'conference', 'wins', 'losses', 'win_pct', 'pace', 
            'off_rating', 'def_rating', 'net_rating', 'efg_pct', 'ts_pct',
            'tov_pct', 'orb_pct', 'ft_rate', 'points_for', 'points_against'
        ]
        
        for col in expected_cols:
            if col not in result.columns:
                result[col] = None
                
        # Fill NA for duplicate/overlapping columns if needed, but for simplicity returning standard schema
        return result[expected_cols].drop_duplicates(subset=['team'])
    
    def normalize_team_name(self, name: str) -> str:
        """Normalize team names across different sources."""
        if pd.isna(name):
            return np.nan
        from config import normalize_team_name as central_normalize
        return central_normalize(name)

    @staticmethod
    def _event_slate_date(value):
        """Map an ESPN UTC timestamp or date-only string to its US slate date."""
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        if isinstance(value, str) and len(value.strip()) == 10:
            ts = pd.to_datetime(value.strip(), errors='coerce')
            return ts.date() if pd.notna(ts) else None
        if isinstance(value, datetime):
            if value.tzinfo is None and (
                value.hour == 0 and value.minute == 0
                and value.second == 0 and value.microsecond == 0
            ):
                return value.date()
        elif isinstance(value, date):
            return value
        ts = pd.to_datetime(value, utc=True, errors='coerce')
        if pd.isna(ts):
            return None
        return (ts - pd.Timedelta(hours=8)).date()

    @staticmethod
    def _us_slate_today(now=None) -> date:
        """Return the current US slate date (ESPN's date parameter)."""
        if now is None:
            now_utc = pd.Timestamp.now(tz='UTC')
        else:
            now_ts = pd.Timestamp(now)
            now_utc = (
                now_ts.tz_localize('UTC')
                if now_ts.tzinfo is None
                else now_ts.tz_convert('UTC')
            )
        return (now_utc - pd.Timedelta(hours=8)).date()

    @classmethod
    def _recent_games_cache_needs_sync(cls, df: Optional[pd.DataFrame],
                                       file_age_hours: Optional[float] = None,
                                       max_age_hours: float = 2.0,
                                       now=None) -> bool:
        """Decide whether the cached scoreboard needs a fresh ESPN sync.

        File mtime alone is not enough: a cache can be written recently while
        still holding old SCHEDULED/IN_PROGRESS rows for games that have since
        finished, or old finished games with a touched timestamp.
        """
        if df is None or df.empty or 'date' not in df.columns:
            return True
        if file_age_hours is not None and file_age_hours >= max_age_hours:
            return True

        now_utc = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
        now_utc = (
            now_utc.tz_localize('UTC')
            if now_utc.tzinfo is None
            else now_utc.tz_convert('UTC')
        )
        dates = pd.to_datetime(df['date'], errors='coerce', utc=True)
        status = (
            df['status'].astype(str).str.upper()
            if 'status' in df.columns
            else pd.Series('', index=df.index)
        )
        final_from_status = status.str.contains('FINAL', na=False)
        final_from_score = pd.Series(False, index=df.index)
        if 'home_score' in df.columns and 'away_score' in df.columns:
            hs = pd.to_numeric(df['home_score'], errors='coerce')
            aw = pd.to_numeric(df['away_score'], errors='coerce')
            final_from_score = (hs > 0) & (aw > 0)
        terminal_from_status = status.str.contains(
            r'FINAL|POSTPONED|CANCELED|CANCELLED', regex=True, na=False
        )
        settled = final_from_status | final_from_score | terminal_from_status

        # A non-final row whose scheduled start is hours in the past means the
        # cache has not been refreshed since that game ended.
        overdue = (~settled) & dates.notna() & (
            dates < now_utc - pd.Timedelta(hours=6)
        )
        if overdue.any():
            return True

        latest = dates.max()
        if pd.isna(latest):
            return True
        if latest < now_utc - pd.Timedelta(hours=48):
            return True
        return False

    def auto_sync_recent_games(self) -> None:
        """Refresh recent ESPN games using content freshness, not mtime alone."""
        import os
        from config import RAW_DIR
        from processing.snapshot_metadata import record_snapshots

        espn_path = os.path.join(RAW_DIR, 'espn_recent_games.csv')
        existing = None
        file_age_hours = None
        if os.path.exists(espn_path):
            try:
                existing = pd.read_csv(espn_path)
                file_age_hours = max(
                    0.0,
                    (
                        datetime.now(timezone.utc).timestamp()
                        - os.path.getmtime(espn_path)
                    ) / 3600.0,
                )
            except Exception as exc:
                logger.warning(f"Could not read cached {espn_path}: {exc}")
                existing = None

        if not self._recent_games_cache_needs_sync(
            existing, file_age_hours=file_age_hours, max_age_hours=2.0
        ):
            return

        try:
            from collectors.espn_collector import ESPNCollector
            collector = ESPNCollector()
            end_slate = self._us_slate_today()
            start_slate = end_slate - timedelta(days=3)
            fetched = collector.get_scoreboard_range(
                start_slate.strftime('%Y%m%d'),
                end_slate.strftime('%Y%m%d'),
            )
            if fetched is None or fetched.empty:
                logger.warning(
                    "auto_sync_recent_games: ESPN returned no games; keeping existing cache"
                )
                return

            fetched = fetched.copy()
            if 'season_type' in fetched.columns:
                fetched = fetched[~fetched['season_type'].isin(
                    [1, 1.0, '1', '1.0', 3, 3.0, '3', '3.0']
                )].copy()
            if 'date' in fetched.columns:
                fetched_slates = fetched['date'].apply(self._event_slate_date)
                fetched = fetched[
                    fetched_slates.apply(
                        lambda d: d is not None and start_slate <= d <= end_slate
                    )
                ].copy()
            if fetched.empty:
                logger.warning(
                    "auto_sync_recent_games: ESPN returned no regular-season games in "
                    f"{start_slate}..{end_slate}; keeping existing cache"
                )
                return

            if existing is not None and not existing.empty:
                keep = existing.copy()
                if 'date' in keep.columns:
                    old_slates = keep['date'].apply(self._event_slate_date)
                    in_window = old_slates.apply(
                        lambda d: d is not None and start_slate <= d <= end_slate
                    )
                    status = (
                        keep['status'].astype(str).str.upper()
                        if 'status' in keep.columns
                        else pd.Series('', index=keep.index)
                    )
                    final = status.str.contains('FINAL', na=False)
                    if 'home_score' in keep.columns and 'away_score' in keep.columns:
                        hs = pd.to_numeric(keep['home_score'], errors='coerce')
                        aw = pd.to_numeric(keep['away_score'], errors='coerce')
                        final = final | ((hs > 0) & (aw > 0))
                    # Drop stale non-final rows and any rows superseded by fetched.
                    keep = keep[~(in_window & ~final)]
                    if 'game_id' in keep.columns and 'game_id' in fetched.columns:
                        fetched_ids = set(fetched['game_id'].astype(str))
                        keep = keep[~keep['game_id'].astype(str).isin(fetched_ids)]
                combined = pd.concat([keep, fetched], ignore_index=True)
            else:
                combined = fetched

            if 'game_id' in combined.columns:
                combined = combined.drop_duplicates(subset=['game_id'], keep='last')
            if 'date' in combined.columns:
                order = pd.to_datetime(combined['date'], errors='coerce', utc=True)
                combined = combined.assign(_sort_date=order).sort_values(
                    '_sort_date', kind='mergesort'
                ).drop(columns=['_sort_date']).reset_index(drop=True)
            combined.to_csv(espn_path, index=False)
            record_snapshots(
                [os.path.basename(espn_path)], raw_dir=RAW_DIR
            )
            logger.info(
                f"Auto-synced {len(fetched)} recent games "
                f"({start_slate}..{end_slate}) to {espn_path}"
            )
        except Exception as e:
            logger.error(f"auto_sync_recent_games failed: {e}", exc_info=True)

    def load_all_games(self) -> pd.DataFrame:
        """Load and merge all game records from ESPN recent games and SDV historical games."""
        import os
        from config import RAW_DIR
        
        # Ensure latest finished games are synced before loading
        self.auto_sync_recent_games()
        
        espn_path = os.path.join(RAW_DIR, 'espn_recent_games.csv')
        sdv_path = os.path.join(RAW_DIR, 'sdv_team_box.csv')
        
        espn_df = pd.DataFrame()
        if os.path.exists(espn_path):
            try:
                espn_df = pd.read_csv(espn_path)
            except Exception as e:
                logger.warning(f"Error loading {espn_path}: {e}")
                
        sdv_df = pd.DataFrame()
        if os.path.exists(sdv_path):
            try:
                sdv_df = pd.read_csv(sdv_path)
            except Exception as e:
                logger.warning(f"Error loading {sdv_path}: {e}")
                
        merged = self.merge_game_data(espn_df, sdv_df)
        logger.info(f"DataMerger: Combined {len(espn_df)} ESPN games and {len(sdv_df)} SDV records -> {len(merged)} unified games")
        return merged

