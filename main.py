"""NBA Data Analysis & Betting Trends System.

CLI entry point that orchestrates data collection, processing, and analysis
for NBA Over/Under and Spread betting trends.

Usage:
    python main.py today                # Analyze all of today's games
    python main.py today --date 20260325 # Analyze games for a specific date
    python main.py teams                # List all NBA teams
    python main.py roster "Boston Celtics"  # Show team roster
    python main.py standings            # View current standings
    python main.py matchup "Boston Celtics" "Los Angeles Lakers"
    python main.py matchup "Boston Celtics" "Los Angeles Lakers" --spread -5.5 --ou 225.5
    python main.py refresh              # Refresh all cached data
"""

import argparse
import logging
import sys
import os
from datetime import datetime, timedelta, timezone

# Fix Windows console encoding for emoji/unicode
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from config import ensure_dirs, NBA_SEASON, NBA_API_SEASON

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('nba')


def cmd_today(args):
    """Analyze all of today's games."""
    from collectors.espn_collector import ESPNCollector
    from analysis.trend_analyzer import TrendAnalyzer
    from processing.feature_engineering import FeatureEngineer
    from reports.game_report import GameReporter
    from reports.daily_slate import DailySlate

    logger.info("Fetching today's NBA games...")
    espn = ESPNCollector()

    # Get game logs for feature engineering
    logger.info("Loading game history for analysis...")
    scoreboard_history = _load_game_history(espn)

    # Try to load advanced stats
    team_advanced = _load_advanced_stats()

    # Setup analysis pipeline (share ESPN's season calendar with the freshness gate)
    fe = FeatureEngineer(
        scoreboard_history,
        team_advanced,
        scheduled_dates=espn.get_scheduled_slate_dates(),
    )
    analyzer = TrendAnalyzer(fe)
    reporter = GameReporter()
    slate = DailySlate(espn, fe, analyzer, reporter)

    # Analyze
    date_str = args.date if hasattr(args, 'date') and args.date else None
    if date_str:
        report = slate.analyze_date(date_str)
    else:
        report = slate.analyze_today()

    print(report)


def cmd_teams(args):
    """List all NBA teams."""
    from collectors.espn_collector import ESPNCollector

    espn = ESPNCollector()
    teams = espn.get_all_teams()

    if teams.empty:
        print("Could not fetch teams data.")
        return

    print(f"\n{'='*60}")
    print(f"  🏀 NBA {NBA_SEASON} — All Teams")
    print(f"{'='*60}")
    for _, row in teams.iterrows():
        print(f"  [{row.get('abbreviation', 'N/A'):>4}] {row.get('display_name', 'Unknown')}")
    print(f"{'='*60}")
    print(f"  Total: {len(teams)} teams\n")


def cmd_roster(args):
    """Show team roster."""
    from collectors.espn_collector import ESPNCollector

    espn = ESPNCollector()
    teams = espn.get_all_teams()

    if teams.empty:
        print("Could not fetch teams data.")
        return

    # Find team by name (fuzzy match)
    team_name = args.team_name
    match = teams[teams['display_name'].str.contains(team_name, case=False, na=False)]

    if match.empty:
        print(f"Team '{team_name}' not found. Available teams:")
        for _, row in teams.iterrows():
            print(f"  - {row['display_name']}")
        return

    team_row = match.iloc[0]
    team_id = team_row['team_id']
    roster = espn.get_team_roster(int(team_id))

    if roster.empty:
        print(f"Could not fetch roster for {team_row['display_name']}")
        return

    print(f"\n{'='*70}")
    print(f"  🏀 {team_row['display_name']} — {NBA_SEASON} Roster")
    print(f"{'='*70}")
    print(f"  {'#':<4} {'Name':<25} {'Pos':<8} {'Ht':<8} {'Exp':<5} {'College':<20}")
    print(f"  {'-'*66}")
    for _, p in roster.iterrows():
        jersey = str(p.get('jersey', '')).ljust(4) if p.get('jersey') else '  - '
        name = str(p.get('name', 'Unknown'))[:24].ljust(25)
        pos = str(p.get('position', 'N/A'))[:7].ljust(8)
        ht = str(p.get('height', 'N/A'))[:7].ljust(8)
        exp = str(p.get('experience', 'R'))[:4].ljust(5)
        college = str(p.get('college', '-'))[:19].ljust(20)
        print(f"  {jersey}{name}{pos}{ht}{exp}{college}")
    print(f"{'='*70}")
    print(f"  Total: {len(roster)} players\n")


def cmd_standings(args):
    """Show current standings."""
    from collectors.espn_collector import ESPNCollector

    espn = ESPNCollector()
    standings = espn.get_standings()

    if standings.empty:
        print("Could not fetch standings.")
        return

    print(f"\n{'='*75}")
    print(f"  🏀 NBA {NBA_SEASON} Standings")
    print(f"{'='*75}")

    for conf in standings['conference'].unique():
        conf_teams = standings[standings['conference'] == conf].copy()
        print(f"\n  📋 {conf}")
        print(f"  {'Team':<25} {'W':>3} {'L':>3} {'PCT':>6} {'GB':>5} {'Streak':>7} {'Home':>7} {'Away':>7}")
        print(f"  {'-'*70}")
        for _, row in conf_teams.iterrows():
            team = str(row.get('team', ''))[:24].ljust(25)
            w = str(int(row.get('wins', 0))).rjust(3)
            l = str(int(row.get('losses', 0))).rjust(3)
            pct = f"{row.get('win_pct', 0):.3f}".rjust(6)
            gb = str(row.get('games_behind', '-')).rjust(5)
            streak = str(row.get('streak', '-')).rjust(7)
            home = str(row.get('home_record', '-')).rjust(7)
            away = str(row.get('away_record', '-')).rjust(7)
            print(f"  {team}{w}{l}{pct}{gb}{streak}{home}{away}")

    print(f"\n{'='*75}\n")


def _resolve_matchup_slate_date(date_arg=None):
    """Return the US slate date (YYYY-MM-DD) used for scoreboard/odds lookup."""
    if date_arg:
        raw = str(date_arg).strip().replace('-', '').replace('/', '')
        try:
            return datetime.strptime(raw[:8], '%Y%m%d').strftime('%Y-%m-%d')
        except ValueError:
            raise ValueError(
                f"Invalid date {date_arg!r}; expected YYYYMMDD or YYYY-MM-DD"
            )
    return (datetime.now(timezone.utc) - timedelta(hours=8)).strftime('%Y-%m-%d')


def _find_scoreboard_game(scoreboard, home_team, away_team):
    """Find the scoreboard row for a matchup after normalizing team aliases."""
    if scoreboard is None or getattr(scoreboard, 'empty', True):
        return None
    from config import normalize_team_name
    target_home = normalize_team_name(home_team) or home_team
    target_away = normalize_team_name(away_team) or away_team
    for _, game in scoreboard.iterrows():
        raw_home = game.get('home_team', '')
        raw_away = game.get('away_team', '')
        gh = normalize_team_name(raw_home) or raw_home
        ga = normalize_team_name(raw_away) or raw_away
        if gh == target_home and ga == target_away:
            return game
    return None


def cmd_matchup(args):
    """Analyze a specific matchup."""
    from collectors.espn_collector import ESPNCollector
    from analysis.trend_analyzer import TrendAnalyzer
    from processing.feature_engineering import FeatureEngineer
    from reports.game_report import GameReporter

    espn = ESPNCollector()
    logger.info("Loading game history for analysis...")
    game_history = _load_game_history(espn)
    team_advanced = _load_advanced_stats()

    fe = FeatureEngineer(
        game_history,
        team_advanced,
        scheduled_dates=espn.get_scheduled_slate_dates(),
    )
    analyzer = TrendAnalyzer(fe)
    reporter = GameReporter()

    home_team = args.home_team
    away_team = args.away_team
    spread = args.spread if hasattr(args, 'spread') and args.spread else None
    ou = args.ou if hasattr(args, 'ou') and args.ou else None
    slate_date = _resolve_matchup_slate_date(getattr(args, 'date', None))

    scoreboard = None
    scoreboard_loaded = False

    def get_slate_scoreboard():
        nonlocal scoreboard, scoreboard_loaded
        if not scoreboard_loaded:
            scoreboard_loaded = True
            try:
                scoreboard = espn.get_scoreboard(slate_date.replace('-', ''))
            except Exception as e:
                logger.warning(f"Could not fetch ESPN scoreboard for {slate_date}: {e}")
                scoreboard = None
        return scoreboard

    # Try to get current odds (ESPN keyless feed first, The Odds API fallback)
    odds_data = None
    if spread is None or ou is None:
        try:
            from collectors.odds_collector import OddsCollector
            logger.info(f"Fetching live Vegas lines for slate {slate_date}...")
            odds_coll = OddsCollector()
            matched = _find_scoreboard_game(
                get_slate_scoreboard(), home_team, away_team
            )
            game_id = None
            if matched is not None and matched.get('game_id') is not None:
                game_id = str(matched.get('game_id')) or None
            odds_data = odds_coll.get_game_odds(
                home_team, away_team, game_id=game_id, game_date=slate_date
            )
            c_spread, c_total = odds_coll.get_consensus_lines(odds_data)
            
            if spread is None and c_spread is not None:
                spread = c_spread
                logger.info(f"Auto-detected Consensus Spread: {home_team} {c_spread}")
            
            if ou is None and c_total is not None:
                ou = c_total
                logger.info(f"Auto-detected Consensus O/U: {c_total}")
        except Exception as e:
            logger.warning(f"Could not fetch live odds: {e}")

    # Fallback to ESPN scoreboard if needed
    if spread is None or ou is None:
        logger.info(f"Checking ESPN scoreboard for slate {slate_date}...")
        matched = _find_scoreboard_game(get_slate_scoreboard(), home_team, away_team)
        if matched is not None:
            raw_ou = matched.get('over_under')
            if ou is None and raw_ou is not None and raw_ou == raw_ou:
                try:
                    ou = float(raw_ou)
                except (TypeError, ValueError):
                    pass
            raw_spread = matched.get('spread')
            if spread is None and raw_spread is not None and raw_spread == raw_spread:
                from config import calculate_home_spread
                spread = calculate_home_spread(raw_spread, home_team, away_team)

    analysis = analyzer.full_matchup_analysis(
        home_team=home_team,
        away_team=away_team,
        spread_line=spread,
        over_under_line=ou,
        game_date=slate_date,
    )

    game_info = {
        'date': slate_date,
        'venue': 'TBD',
        'spread_text': f"{home_team} {spread}" if spread else "N/A",
        'over_under': ou,
        'odds_data': odds_data
    }

    report = reporter.format_matchup_report(analysis, game_info)
    print(report)


def cmd_refresh(args):
    """Refresh all cached data."""
    from processing.data_health import log_cache_health
    from processing.snapshot_metadata import record_snapshots

    ensure_dirs()

    advanced_only = bool(getattr(args, 'advanced_stats_only', False))
    skip_advanced = bool(getattr(args, 'skip_advanced_stats', False))
    if advanced_only and skip_advanced:
        raise ValueError(
            "--advanced-stats-only and --skip-advanced-stats cannot be combined"
        )

    logger.info("Refreshing data from all sources...")
    failed_sources = []

    if not advanced_only:
        from collectors.espn_collector import ESPNCollector

        # ESPN data
        logger.info("=== ESPN Data ===")
        espn = ESPNCollector()

        teams = espn.get_all_teams()
        if not teams.empty:
            teams.to_csv('data/raw/espn_teams.csv', index=False)
            logger.info(f"Saved {len(teams)} teams")
        else:
            failed_sources.append('espn_teams')
            logger.warning("HEALTH refresh: espn_teams returned empty; cache left untouched")

        standings = espn.get_standings()
        if not standings.empty:
            standings.to_csv('data/raw/espn_standings.csv', index=False)
            logger.info(f"Saved standings for {len(standings)} teams")
        else:
            failed_sources.append('espn_standings')
            logger.warning("HEALTH refresh: espn_standings returned empty; cache left untouched")

        rosters = espn.get_all_rosters()
        if not rosters.empty:
            rosters.to_csv('data/raw/espn_rosters.csv', index=False)
            logger.info(f"Saved {len(rosters)} player records")
        else:
            failed_sources.append('espn_rosters')
            logger.warning("HEALTH refresh: espn_rosters returned empty; cache left untouched")

        # Recent games (last 180 days for full season).
        # ESPN's `dates` parameter uses the US slate date, not server-local time.
        end = datetime.now(timezone.utc) - timedelta(hours=8)
        start = end - timedelta(days=180)
        recent = espn.get_scoreboard_range(
            start.strftime('%Y%m%d'),
            end.strftime('%Y%m%d')
        )
        if not recent.empty:
            recent.to_csv('data/raw/espn_recent_games.csv', index=False)
            record_snapshots(['espn_recent_games.csv'], raw_dir='data/raw')
            logger.info(f"Saved {len(recent)} recent games")
        else:
            failed_sources.append('espn_recent_games')
            logger.warning("HEALTH refresh: espn_recent_games returned empty; cache left untouched")

        # Incremental ESPN box-score backup (separate files + separate metadata;
        # never read by v4 freshness/alert/model paths).
        try:
            from collectors.espn_boxscore_collector import ESPNBoxscoreCollector
            boxscore = ESPNBoxscoreCollector()
            box_stats = boxscore.update()
            logger.info("ESPN boxscore backup refresh: %s", box_stats)
        except Exception as e:
            failed_sources.append('espn_boxscore')
            logger.warning(
                "ESPN boxscore backup refresh failed (primary data untouched): %s", e
            )

        # Derived display/backup tables + separate health check. These outputs
        # are never read by the v4 freshness gate, kill switch or alert path.
        try:
            from processing.espn_derived import build_and_write
            derived_stats = build_and_write()
            logger.info("ESPN derived stats refresh: %s", derived_stats)
        except Exception as e:
            failed_sources.append('espn_derived')
            logger.warning(
                "ESPN derived stats refresh failed (primary data untouched): %s", e
            )
        try:
            from processing.espn_derived import log_backup_health
            log_backup_health(log=logger)
        except Exception as e:
            failed_sources.append('espn_derived_health')
            logger.warning(
                "ESPN derived health check failed (primary data untouched): %s", e
            )

        # SDV historical data
        logger.info("=== SportsDataverse Historical Data ===")
        try:
            from collectors.sdv_collector import SDVCollector
            sdv = SDVCollector()
            sdv.save_raw_data()
            logger.info("SDV historical data refresh completed")
        except Exception as e:
            failed_sources.append('sdv')
            logger.warning(f"SDV data refresh failed (may need pip install sportsdataverse): {e}")

    if skip_advanced:
        logger.info(
            "Skipping nba_api advanced stats refresh (--skip-advanced-stats); "
            "freshness gate will stay fail-closed until a residential-IP refresh runs"
        )
    else:
        # Advanced stats (stats.nba.com blocks cloud/CI IPs such as GitHub
        # Actions; run this path locally or with --advanced-stats-only).
        logger.info("=== Advanced Stats (nba_api) ===")
        try:
            from collectors.advanced_stats_collector import AdvancedStatsCollector
            adv = AdvancedStatsCollector(season=NBA_API_SEASON)
            adv.save_raw_data()
            logger.info("Advanced stats refresh completed")
        except Exception as e:
            failed_sources.append('advanced_stats')
            logger.error(f"HEALTH refresh failed: advanced stats: {e}")
            raise

    cache_health = log_cache_health(log=logger)
    fresh_count = sum(
        1 for info in cache_health.values()
        if info.get('exists') and not info.get('stale')
    )
    logger.info(
        "Refresh summary: failed_datasets=%s, fresh_cache_files=%d/%d",
        failed_sources or 'none', fresh_count, len(cache_health),
    )
    logger.info("Data refresh complete!")


def _load_game_history(espn):
    """Load game history from cached files or fetch from ESPN.

    Uses a content-aware freshness check (mtime alone can hide stale SCHEDULED
    rows) and an incremental update anchored on the latest *finished* game,
    never on future scheduled rows. ESPN's ``dates`` parameter uses US slate
    dates rather than the server's local date.
    """
    import pandas as pd
    from processing.data_merger import DataMerger
    from processing.snapshot_metadata import record_snapshots

    cache_path = 'data/raw/espn_recent_games.csv'
    max_age_hours = 6
    excluded_season_types = [1, 1.0, '1', '1.0', 3, 3.0, '3', '3.0']

    merger = DataMerger()
    today_slate = merger._us_slate_today()
    full_start_slate = today_slate - timedelta(days=180)

    def _completed_regular(df):
        if df is None or df.empty:
            return pd.DataFrame()
        out = df.copy()
        if 'home_score' in out.columns and 'away_score' in out.columns:
            hs = pd.to_numeric(out['home_score'], errors='coerce')
            away_s = pd.to_numeric(out['away_score'], errors='coerce')
            out = out[(hs > 0) | (away_s > 0)].copy()
        if 'season_type' in out.columns:
            out = out[~out['season_type'].isin(excluded_season_types)].copy()
        return out

    espn_games = pd.DataFrame()

    # Case 1: No cache exists → full fetch 180 days
    if not os.path.exists(cache_path):
        logger.info("No cached data found, fetching last 180 days from ESPN...")
        games = espn.get_scoreboard_range(
            full_start_slate.strftime('%Y%m%d'),
            today_slate.strftime('%Y%m%d')
        )
        if games is not None and not games.empty:
            games = _completed_regular(games)
            ensure_dirs()
            if not games.empty:
                games.to_csv(cache_path, index=False)
                record_snapshots(
                    [os.path.basename(cache_path)], raw_dir=os.path.dirname(cache_path)
                )
                logger.info(f"Cached {len(games)} games to {cache_path}")
        espn_games = games if games is not None else pd.DataFrame()

    else:
        existing = pd.read_csv(cache_path)
        file_age_hours = max(
            0.0,
            (
                datetime.now(timezone.utc).timestamp()
                - os.path.getmtime(cache_path)
            ) / 3600.0,
        )

        if not merger._recent_games_cache_needs_sync(
            existing, file_age_hours=file_age_hours, max_age_hours=max_age_hours
        ):
            logger.info(
                f"Loading cached game history ({file_age_hours:.1f}h old, content fresh)"
            )
            espn_games = existing
        else:
            logger.info(
                f"Game history cache is {file_age_hours:.1f}h old or content is stale. "
                "Running incremental update..."
            )
            # Anchor only on finished games; scheduled rows can be days ahead
            # (or hold an old stale fixture) and must not set the fetch window.
            finished_existing = _completed_regular(existing)
            fetch_start_date = full_start_slate
            if not finished_existing.empty and 'date' in finished_existing.columns:
                parsed_finished = pd.to_datetime(
                    finished_existing['date'], errors='coerce', utc=True
                )
                latest_finished = parsed_finished.max()
                if pd.notna(latest_finished):
                    latest_slate = merger._event_slate_date(latest_finished)
                    if latest_slate is not None:
                        fetch_start_date = max(
                            latest_slate - timedelta(days=1),
                            full_start_slate,
                        )

            fetch_start = fetch_start_date.strftime('%Y%m%d')
            fetch_end = today_slate.strftime('%Y%m%d')
            logger.info(f"Fetching games from {fetch_start} to {fetch_end}...")
            new_games = espn.get_scoreboard_range(fetch_start, fetch_end)
            if new_games is None:
                new_games = pd.DataFrame()

            if not new_games.empty:
                new_games = _completed_regular(new_games)
                # Guard against collectors that return their fallback cache
                # for ranges without games.
                if not new_games.empty and 'date' in new_games.columns:
                    new_slates = new_games['date'].apply(merger._event_slate_date)
                    new_games = new_games[
                        new_slates.apply(
                            lambda d: d is not None
                            and fetch_start_date <= d <= today_slate
                        )
                    ].copy()

            if not new_games.empty:
                if not existing.empty and 'date' in existing.columns:
                    old_slates = existing['date'].apply(merger._event_slate_date)
                    in_window = old_slates.apply(
                        lambda d: d is not None
                        and fetch_start_date <= d <= today_slate
                    )
                    old_kept = existing[~in_window].copy()
                else:
                    old_kept = existing.copy()

                combined = pd.concat([old_kept, new_games], ignore_index=True)
                if 'game_id' in combined.columns:
                    combined = combined.drop_duplicates(
                        subset=['game_id'], keep='last'
                    )
                if 'date' in combined.columns:
                    order = pd.to_datetime(
                        combined['date'], errors='coerce', utc=True
                    )
                    combined = combined.assign(_sort_date=order).sort_values(
                        '_sort_date', kind='mergesort'
                    ).drop(columns=['_sort_date']).reset_index(drop=True)
                combined.to_csv(cache_path, index=False)
                record_snapshots(
                    [os.path.basename(cache_path)], raw_dir=os.path.dirname(cache_path)
                )
                logger.info(
                    f"Incremental update: {len(new_games)} new/updated games "
                    f"→ total {len(combined)} games cached"
                )
                espn_games = combined
            else:
                # Do not touch the file mtime: no fresh data was obtained.
                logger.info(
                    "No new games found. Using existing cache without refreshing mtime."
                )
                espn_games = existing

    if espn_games.empty:
        games = espn.get_scoreboard_range(
            full_start_slate.strftime('%Y%m%d'),
            today_slate.strftime('%Y%m%d')
        )
        if games is not None and not games.empty:
            games = _completed_regular(games)
            if not games.empty:
                ensure_dirs()
                games.to_csv(cache_path, index=False)
                record_snapshots(
                    [os.path.basename(cache_path)],
                    raw_dir=os.path.dirname(cache_path),
                )
        espn_games = games if games is not None else pd.DataFrame()

    # Merge ESPN recent games with SDV historical games
    sdv_path = 'data/raw/sdv_team_box.csv'
    sdv_df = pd.DataFrame()
    if os.path.exists(sdv_path):
        try:
            sdv_df = pd.read_csv(sdv_path)
        except Exception as e:
            logger.warning(f"Error reading SDV data: {e}")

    unified_games = merger.merge_game_data(espn_games, sdv_df)
    if unified_games is None or unified_games.empty:
        logger.error(
            "HEALTH refresh: unified game history is empty "
            "(espn_recent_games.csv / sdv_team_box.csv missing or unreadable)"
        )
    else:
        logger.info(f"Loaded {len(unified_games)} unified games for analysis")
    return unified_games



def _load_advanced_stats():
    """Load advanced stats from cache if available.

    Carries the committed snapshot timestamp (not file mtime, which git
    checkout resets) so downstream freshness checks fail closed when the
    snapshot is old or has no recorded timestamp.
    """
    import pandas as pd
    import os
    from processing.snapshot_metadata import get_snapshot_timestamp

    cache_path = 'data/raw/nba_api_advanced.csv'
    if os.path.exists(cache_path):
        logger.info(f"Loading cached advanced stats from {cache_path}")
        df = pd.read_csv(cache_path)
        snap = get_snapshot_timestamp(
            os.path.basename(cache_path), raw_dir=os.path.dirname(cache_path)
        )
        if snap is not None:
            df['snapshot_at'] = snap
        else:
            logger.warning(
                "HEALTH advanced stats snapshot has no recorded timestamp; "
                "freshness gate will mark it stale"
            )
        return df

    logger.info("No cached advanced stats found. Run --refresh to fetch.")
    return None


def main():
    parser = argparse.ArgumentParser(
        description='NBA Data Analysis & Betting Trends System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    subparsers = parser.add_subparsers(dest='command')

    # --today / --date
    today_parser = subparsers.add_parser('today', help="Analyze today's games")
    today_parser.add_argument('--date', '-d', type=str, default=None,
                              help='Specific date in YYYYMMDD format')
    today_parser.set_defaults(func=cmd_today)

    # --teams
    teams_parser = subparsers.add_parser('teams', help='List all NBA teams')
    teams_parser.set_defaults(func=cmd_teams)

    # --roster
    roster_parser = subparsers.add_parser('roster', help='Show team roster')
    roster_parser.add_argument('team_name', type=str, help='Team name (partial match OK)')
    roster_parser.set_defaults(func=cmd_roster)

    # --standings
    standings_parser = subparsers.add_parser('standings', help='Show current standings')
    standings_parser.set_defaults(func=cmd_standings)

    # --matchup
    matchup_parser = subparsers.add_parser('matchup', help='Analyze a matchup')
    matchup_parser.add_argument('home_team', type=str, help='Home team name')
    matchup_parser.add_argument('away_team', type=str, help='Away team name')
    matchup_parser.add_argument('--spread', type=float, default=None,
                                help='Spread line (e.g., -5.5)')
    matchup_parser.add_argument('--ou', type=float, default=None,
                                help='Over/Under line (e.g., 225.5)')
    matchup_parser.add_argument('--date', '-d', type=str, default=None,
                                help='Slate date for odds lookup (YYYYMMDD or YYYY-MM-DD)')
    matchup_parser.set_defaults(func=cmd_matchup)

    # --refresh
    refresh_parser = subparsers.add_parser('refresh', help='Refresh all cached data')
    refresh_parser.add_argument(
        '--skip-advanced-stats',
        action='store_true',
        help='Skip nba_api stats (stats.nba.com blocks cloud/CI runners)'
    )
    refresh_parser.add_argument(
        '--advanced-stats-only',
        action='store_true',
        help='Only refresh nba_api datasets (run from a residential IP)'
    )
    refresh_parser.set_defaults(func=cmd_refresh)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nAborted.")
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
