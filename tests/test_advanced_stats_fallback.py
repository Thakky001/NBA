"""Tests for AdvancedStatsCollector fallback and ESPN supplementation."""

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from collectors.advanced_stats_collector import AdvancedStatsCollector


class TestGameLogsFallback(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.raw = os.path.join(self.tmp, 'raw')
        os.makedirs(self.raw)
        self.collector = AdvancedStatsCollector(season='2026-27', max_retries=1)
        self.dir_patch = patch.object(self.collector, '_resolve_raw_dir', return_value=self.raw)
        self.dir_patch.start()

    def tearDown(self):
        self.dir_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_cache(self, latest_date='2026-11-01'):
        df = pd.DataFrame({
            'GAME_ID': ['g1', 'g1'],
            'GAME_DATE': [latest_date, latest_date],
            'TEAM_NAME': ['Boston Celtics', 'Miami Heat'],
            'MATCHUP': ['Boston Celtics vs. Miami Heat', 'Miami Heat @ Boston Celtics'],
            'WL': ['W', 'L'],
            'PTS': [110, 100],
            'PLUS_MINUS': [10, -10],
        })
        df.to_csv(os.path.join(self.raw, 'nba_api_game_logs.csv'), index=False)

    def _write_espn(self):
        df = pd.DataFrame({
            'game_id': ['g2'],
            'date': ['2026-11-15'],
            'home_team': ['Los Angeles Lakers'],
            'away_team': ['Golden State Warriors'],
            'home_score': [120],
            'away_score': [115],
        })
        df.to_csv(os.path.join(self.raw, 'espn_recent_games.csv'), index=False)

    def test_api_failure_returns_cached_data_with_schema(self):
        self._write_cache()
        with patch.object(self.collector, '_retry_call', return_value=None):
            df = self.collector.get_game_logs('T')

        self.assertFalse(df.empty)
        self.assertEqual(len(df), 2)
        # Expected schema columns are coerced even when absent from the cache
        self.assertIn('SEASON_ID', df.columns)
        self.assertIn('TEAM_ID', df.columns)

    def test_api_exception_returns_cached_data(self):
        self._write_cache()
        with patch.object(self.collector, '_retry_call', side_effect=RuntimeError('boom')):
            df = self.collector.get_game_logs('T')

        self.assertFalse(df.empty)
        self.assertEqual(len(df), 2)

    def test_stale_cache_is_supplemented_from_espn(self):
        self._write_cache(latest_date='2026-11-01')
        self._write_espn()
        with patch.object(self.collector, '_retry_call', return_value=None):
            df = self.collector.get_game_logs('T')

        # 2 cached team-rows + 2 supplemental rows (home + away) for the new game
        self.assertEqual(len(df), 4)
        self.assertIn('Los Angeles Lakers', set(df['TEAM_NAME']))
        self.assertIn('Golden State Warriors', set(df['TEAM_NAME']))
        new_rows = df[df['TEAM_NAME'] == 'Los Angeles Lakers']
        self.assertEqual(float(new_rows.iloc[0]['PTS']), 120.0)
        self.assertEqual(new_rows.iloc[0]['WL'], 'W')

    def test_fresh_cache_is_not_supplemented(self):
        self._write_cache(latest_date='2026-11-15')
        self._write_espn()
        with patch.object(self.collector, '_retry_call', return_value=None):
            df = self.collector.get_game_logs('T')

        self.assertEqual(len(df), 2)
        self.assertNotIn('Los Angeles Lakers', set(df['TEAM_NAME']))

    def test_supplement_uses_us_slate_date_and_dedupes_by_slate(self):
        self._write_cache(latest_date='2026-12-21')
        espn = pd.DataFrame({
            'game_id': ['g-slate-22', 'g-slate-23'],
            # UTC Dec 23 00:30Z and Dec 24 00:30Z = US slate Dec 22 and Dec 23
            'date': ['2026-12-23T00:30Z', '2026-12-24T00:30Z'],
            'home_team': ['Los Angeles Lakers', 'Boston Celtics'],
            'away_team': ['Golden State Warriors', 'Miami Heat'],
            'home_score': [120, 111],
            'away_score': [115, 101],
        })
        espn.to_csv(os.path.join(self.raw, 'espn_recent_games.csv'), index=False)
        with patch.object(self.collector, '_retry_call', return_value=None):
            df = self.collector.get_game_logs('T')

        self.assertEqual(len(df), 6)
        new_rows = df[df['GAME_ID'] == 'g-slate-22']
        self.assertEqual(set(new_rows['GAME_DATE']), {'2026-12-22'})
        new_rows2 = df[df['GAME_ID'] == 'g-slate-23']
        self.assertEqual(set(new_rows2['GAME_DATE']), {'2026-12-23'})
        self.assertEqual(
            df.attrs.get('data_source'), 'fallback_cache+espn_supplement'
        )

    def test_cached_slate_same_as_espn_timestamp_is_not_duplicated(self):
        # Cache already covers US slate Dec 23; ESPN's Dec 24 00:30Z event is
        # that same US slate, not a newer day.
        self._write_cache(latest_date='2026-12-23')
        espn = pd.DataFrame({
            'game_id': ['g-same-slate'],
            'date': ['2026-12-24T00:30Z'],
            'home_team': ['Los Angeles Lakers'],
            'away_team': ['Golden State Warriors'],
            'home_score': [120],
            'away_score': [115],
        })
        espn.to_csv(os.path.join(self.raw, 'espn_recent_games.csv'), index=False)
        with patch.object(self.collector, '_retry_call', return_value=None):
            df = self.collector.get_game_logs('T')

        self.assertEqual(len(df), 2)
        self.assertNotIn('Los Angeles Lakers', set(df['TEAM_NAME']))
        self.assertEqual(df.attrs.get('data_source'), 'fallback_cache')

    def test_no_cache_returns_empty_frame(self):
        with patch.object(self.collector, '_retry_call', return_value=None):
            df = self.collector.get_game_logs('T')

        self.assertTrue(df.empty)

    def test_fallback_is_marked_as_cache_not_fresh_api_data(self):
        self._write_cache()
        with patch.object(self.collector, '_retry_call', return_value=None):
            df = self.collector.get_game_logs('T')
        self.assertEqual(df.attrs.get('data_source'), 'fallback_cache')

    def test_save_raw_data_refuses_fallback_and_raises(self):
        stale_path = os.path.join(self.raw, 'nba_api_advanced.csv')
        stale_content = 'TEAM_NAME,GP\nBoston Celtics,15\n'
        with open(stale_path, 'w', encoding='utf-8') as fh:
            fh.write(stale_content)
        os.utime(stale_path, (1000000000, 1000000000))

        live_base = pd.DataFrame({'TEAM_NAME': ['Boston Celtics'], 'GP': [20]})
        live_base.attrs['data_source'] = 'nba_api'
        fallback_adv = pd.DataFrame({'TEAM_NAME': ['Boston Celtics'], 'GP': [15]})
        fallback_adv.attrs['data_source'] = 'fallback_cache'
        live_players = pd.DataFrame({'PLAYER_NAME': ['A'], 'GP': [20]})
        live_players.attrs['data_source'] = 'nba_api'

        data = {
            'base': live_base,
            'advanced': fallback_adv,
            'four_factors': live_base,
            'players': live_players,
            'game_logs': live_base,
            'draft_history': live_base,
        }
        with patch.object(self.collector, 'get_all_advanced_data', return_value=data):
            with self.assertRaises(RuntimeError) as ctx:
                self.collector.save_raw_data(output_dir=self.raw)

        self.assertIn('advanced', str(ctx.exception))
        with open(stale_path, 'r', encoding='utf-8') as fh:
            self.assertEqual(fh.read(), stale_content)
        self.assertEqual(int(os.path.getmtime(stale_path)), 1000000000)
        # Live datasets are still saved.
        self.assertTrue(os.path.exists(os.path.join(self.raw, 'nba_api_base.csv')))
        # Snapshot metadata covers live files only; the failed fallback dataset
        # is not stamped as fresh.
        from processing.snapshot_metadata import load_metadata
        meta = load_metadata(self.raw)
        self.assertIn('nba_api_base.csv', meta)
        self.assertNotIn('nba_api_advanced.csv', meta)

    def test_save_raw_data_records_snapshot_metadata(self):
        live_base = pd.DataFrame({'TEAM_NAME': ['Boston Celtics'], 'GP': [20]})
        live_base.attrs['data_source'] = 'nba_api'
        live_players = pd.DataFrame({'PLAYER_NAME': ['A'], 'GP': [20]})
        live_players.attrs['data_source'] = 'nba_api'
        data = {
            'base': live_base,
            'advanced': live_base,
            'four_factors': live_base,
            'players': live_players,
            'game_logs': live_base,
            'draft_history': live_base,
        }
        with patch.object(self.collector, 'get_all_advanced_data', return_value=data):
            self.collector.save_raw_data(output_dir=self.raw)

        from processing.snapshot_metadata import get_snapshot_timestamp
        for name in (
            'nba_api_base.csv',
            'nba_api_advanced.csv',
            'nba_api_four_factors.csv',
            'nba_api_players.csv',
            'nba_api_game_logs.csv',
        ):
            self.assertIsNotNone(get_snapshot_timestamp(name, raw_dir=self.raw))

    def test_draft_history_fallback_is_optional_and_does_not_raise(self):
        draft_path = os.path.join(self.raw, 'draft_history.csv')
        stale_content = 'PERSON_ID,PLAYER_NAME,SEASON\n1,Old Rookie,2025\n'
        with open(draft_path, 'w', encoding='utf-8') as fh:
            fh.write(stale_content)
        os.utime(draft_path, (1000000000, 1000000000))

        live_base = pd.DataFrame({'TEAM_NAME': ['Boston Celtics'], 'GP': [20]})
        live_base.attrs['data_source'] = 'nba_api'
        fallback_draft = pd.DataFrame({'PLAYER_NAME': ['A']})
        fallback_draft.attrs['data_source'] = 'fallback_cache'
        data = {
            'base': live_base,
            'advanced': live_base,
            'four_factors': live_base,
            'players': live_base,
            'game_logs': live_base,
            'draft_history': fallback_draft,
        }
        with patch.object(self.collector, 'get_all_advanced_data', return_value=data):
            self.collector.save_raw_data(output_dir=self.raw)

        with open(draft_path, 'r', encoding='utf-8') as fh:
            self.assertEqual(fh.read(), stale_content)
        self.assertEqual(int(os.path.getmtime(draft_path)), 1000000000)
        self.assertTrue(os.path.exists(os.path.join(self.raw, 'nba_api_advanced.csv')))


if __name__ == '__main__':
    unittest.main()
