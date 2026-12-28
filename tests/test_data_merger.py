import os
import shutil
import tempfile
import unittest
from datetime import datetime, time as dtime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
from processing.data_merger import DataMerger


class TestDataMerger(unittest.TestCase):
    """Tests for DataMerger addressing Bug 6 (Metric mapping and team normalization)."""

    def setUp(self):
        self.merger = DataMerger()

    def test_merge_team_stats_metric_mapping_bug6(self):
        """Bug 6: Advanced stats with SDV/NBA API column names (tm_tov_pct, oreb_pct, fta_rate, e_pace) should map correctly."""
        espn_standings = pd.DataFrame({
            'team': ['Boston Celtics', 'Los Angeles Clippers'],
            'conference': ['Eastern', 'Western'],
            'wins': [35, 30],
            'losses': [12, 18],
            'win_pct': [0.745, 0.625]
        })

        adv_stats = pd.DataFrame({
            'team_name': ['Boston Celtics', 'LA Clippers'],
            'off_rtg': [118.5, 114.2],
            'def_rtg': [110.1, 111.0],
            'net_rtg': [8.4, 3.2],
            'e_pace': [99.2, 98.4]
        })

        four_factors = pd.DataFrame({
            'teamname': ['BOS', 'LAC'],
            'efg_pct': [0.552, 0.538],
            'tm_tov_pct': [0.121, 0.134],
            'oreb_pct': [0.285, 0.272],
            'fta_rate': [0.245, 0.260]
        })

        merged = self.merger.merge_team_stats(espn_standings, adv_stats, four_factors)

        self.assertEqual(len(merged), 2)
        # Check mapped columns are present and populated
        for col in ['pace', 'off_rating', 'def_rating', 'net_rating', 'tov_pct', 'orb_pct', 'ft_rate']:
            self.assertIn(col, merged.columns, f"Column {col} missing from merged output")
            self.assertTrue(merged[col].notna().all(), f"Column {col} has null values: {merged[col].tolist()}")

        # Check values match
        bos_row = merged[merged['team'] == 'Boston Celtics'].iloc[0]
        self.assertAlmostEqual(bos_row['pace'], 99.2)
        self.assertAlmostEqual(bos_row['tov_pct'], 0.121)
        self.assertAlmostEqual(bos_row['orb_pct'], 0.285)
        self.assertAlmostEqual(bos_row['ft_rate'], 0.245)

    def test_normalize_team_name(self):
        """Verify normalization works for various inputs."""
        self.assertEqual(self.merger.normalize_team_name("LA Clippers"), "Los Angeles Clippers")
        self.assertEqual(self.merger.normalize_team_name("LAC"), "Los Angeles Clippers")
        self.assertEqual(self.merger.normalize_team_name("Clippers"), "Los Angeles Clippers")
        self.assertEqual(self.merger.normalize_team_name("Boston Celtics"), "Boston Celtics")

    def test_merge_game_data_deduplication(self):
        """Verify merge_game_data concatenates and deduplicates games by game_id."""
        espn_games = pd.DataFrame({
            'game_id': ['401584001', '401584002'],
            'date': ['2026-01-10', '2026-01-11'],
            'home_team': ['BOS', 'MIA'],
            'away_team': ['MIA', 'NYK'],
            'home_score': [110, 105],
            'away_score': [100, 102]
        })
        sdv_games = pd.DataFrame({
            'game_id': ['401584001', '401584003'],  # 401584001 is duplicate
            'date': ['2026-01-10', '2026-01-12'],
            'home_team': ['Boston Celtics', 'Denver Nuggets'],
            'away_team': ['Miami Heat', 'LAL'],
            'home_score': [110, 120],
            'away_score': [100, 115]
        })

        merged = self.merger.merge_game_data(espn_games, sdv_games)
        self.assertEqual(len(merged), 3)  # 401584001, 401584002, 401584003



    def test_merge_game_data_excludes_preseason_and_playoffs(self):
        espn_games = pd.DataFrame({
            'game_id': ['1', '2', '3', '4'],
            'date': ['2026-10-10', '2026-05-15', '2026-10-22', '2026-10-24'],
            'home_team': ['BOS', 'BOS', 'BOS', 'BOS'],
            'away_team': ['MIA', 'MIA', 'MIA', 'MIA'],
            'home_score': [95, 98, 120, 125],
            'away_score': [90, 92, 110, 115],
            'season_type': [1, 3, 2, 2]
        })
        merged = self.merger.merge_game_data(espn_games, pd.DataFrame())
        self.assertEqual(len(merged), 2)
        self.assertTrue((merged['game_id'].isin(['3', '4'])).all())

    def test_merge_game_data_sdv_team_box_keeps_home_and_away_distinct(self):
        """Two-row SDV box scores must not copy the home abbreviation into away."""
        sdv_games = pd.DataFrame({
            'SEASON_ID': [22025, 22025],
            'TEAM_ID': [1610612744, 1610612747],
            'TEAM_ABBREVIATION': ['GSW', 'LAL'],
            'TEAM_NAME': ['Golden State Warriors', 'Los Angeles Lakers'],
            'GAME_ID': ['22500002', '22500002'],
            'GAME_DATE': ['2025-10-21', '2025-10-21'],
            'MATCHUP': ['GSW @ LAL', 'LAL vs. GSW'],
            'WL': ['L', 'W'],
            'PTS': [119, 109],
        })
        merged = self.merger.merge_game_data(pd.DataFrame(), sdv_games)
        self.assertEqual(len(merged), 1)
        row = merged.iloc[0]
        self.assertEqual(row['home_team'], 'Los Angeles Lakers')
        self.assertEqual(row['away_team'], 'Golden State Warriors')
        self.assertEqual(row['home_score'], 109)
        self.assertEqual(row['away_score'], 119)
        self.assertEqual(row['total_points'], 228)
        self.assertEqual(row['point_diff'], -10)


class TestRecentGamesAutoSync(unittest.TestCase):
    """Recent scoreboard sync must validate content, not only file mtime."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.raw = os.path.join(self.tmp, 'raw')
        os.makedirs(self.raw)
        self.merger = DataMerger()
        self.raw_patch = patch('config.RAW_DIR', self.raw)
        self.raw_patch.start()

    def tearDown(self):
        self.raw_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _stale_scheduled_cache(self):
        now = datetime.now(timezone.utc)
        today_slate = self.merger._us_slate_today(now)
        stale_slate = today_slate - timedelta(days=2)
        event_dt = datetime.combine(
            stale_slate + timedelta(days=1), dtime(0, 30), tzinfo=timezone.utc
        )
        df = pd.DataFrame([{
            'game_id': 'g-stale',
            'date': event_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'status': 'STATUS_SCHEDULED',
            'season_type': 2,
            'home_team': 'Boston Celtics',
            'away_team': 'Miami Heat',
            'home_score': 0,
            'away_score': 0,
        }])
        path = os.path.join(self.raw, 'espn_recent_games.csv')
        df.to_csv(path, index=False)
        return path, df, event_dt, today_slate

    def test_us_slate_today_uses_us_eastern_game_day(self):
        self.assertEqual(
            self.merger._us_slate_today('2026-12-26T04:34:00Z').isoformat(),
            '2026-12-25',
        )
        self.assertEqual(
            self.merger._us_slate_today('2026-12-26T09:00:00Z').isoformat(),
            '2026-12-26',
        )

    def test_fresh_mtime_with_stale_scheduled_row_triggers_sync(self):
        path, _, event_dt, today_slate = self._stale_scheduled_cache()
        # mtime is "fresh" (<2h) but content still has an overdue scheduled row.
        os.utime(path, None)

        final = pd.DataFrame([{
            'game_id': 'g-stale',
            'date': event_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'status': 'STATUS_FINAL',
            'season_type': 2,
            'home_team': 'Boston Celtics',
            'away_team': 'Miami Heat',
            'home_score': 112,
            'away_score': 104,
        }])
        fake = MagicMock()
        fake.get_scoreboard_range.return_value = final
        with patch('collectors.espn_collector.ESPNCollector', return_value=fake):
            self.merger.auto_sync_recent_games()

        fake.get_scoreboard_range.assert_called_once_with(
            (today_slate - timedelta(days=3)).strftime('%Y%m%d'),
            today_slate.strftime('%Y%m%d'),
        )
        saved = pd.read_csv(path)
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved.iloc[0]['status'], 'STATUS_FINAL')
        self.assertEqual(int(saved.iloc[0]['home_score']), 112)
        from processing.snapshot_metadata import get_snapshot_timestamp
        self.assertIsNotNone(
            get_snapshot_timestamp('espn_recent_games.csv', raw_dir=self.raw)
        )

    def test_fresh_mtime_and_final_recent_content_skips_sync(self):
        path = os.path.join(self.raw, 'espn_recent_games.csv')
        recent = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime(
            '%Y-%m-%dT%H:%M:%SZ'
        )
        pd.DataFrame([{
            'game_id': 'g-fresh',
            'date': recent,
            'status': 'STATUS_FINAL',
            'season_type': 2,
            'home_team': 'Boston Celtics',
            'away_team': 'Miami Heat',
            'home_score': 110,
            'away_score': 100,
        }]).to_csv(path, index=False)
        os.utime(path, None)

        fake_cls = MagicMock()
        with patch('collectors.espn_collector.ESPNCollector', fake_cls):
            self.merger.auto_sync_recent_games()

        fake_cls.assert_not_called()

    def test_sync_failure_is_logged_as_error(self):
        self._stale_scheduled_cache()
        fake = MagicMock()
        fake.get_scoreboard_range.side_effect = RuntimeError('espn down')
        with patch('collectors.espn_collector.ESPNCollector', return_value=fake):
            with self.assertLogs('processing.data_merger', level='ERROR') as logs:
                self.merger.auto_sync_recent_games()
        self.assertTrue(any('auto_sync_recent_games failed' in line for line in logs.output))


if __name__ == '__main__':
    unittest.main()
