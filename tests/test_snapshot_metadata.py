"""Tests for committed snapshot timestamps and CI-safe refresh modes."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd

import main
from collectors.espn_collector import ESPNCollector
from processing import snapshot_metadata
from processing.data_health import measure_cache_health
from processing.player_rating import PlayerRatingEngine


class TestSnapshotMetadata(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_record_and_read_round_trip_preserves_other_entries(self):
        first = snapshot_metadata.record_snapshots(
            ['nba_api_advanced.csv'],
            snapshot_at='2026-12-28T03:00:00Z',
            raw_dir=self.tmp,
        )
        self.assertIn('nba_api_advanced.csv', first)
        snapshot_metadata.record_snapshots(
            ['nba_api_players.csv'],
            snapshot_at='2026-12-28T04:00:00Z',
            raw_dir=self.tmp,
        )

        adv = snapshot_metadata.get_snapshot_timestamp(
            'nba_api_advanced.csv', raw_dir=self.tmp
        )
        players = snapshot_metadata.get_snapshot_timestamp(
            'nba_api_players.csv', raw_dir=self.tmp
        )
        self.assertEqual(
            adv, pd.Timestamp('2026-12-28T03:00:00Z')
        )
        self.assertEqual(
            players, pd.Timestamp('2026-12-28T04:00:00Z')
        )
        self.assertIsNone(
            snapshot_metadata.get_snapshot_timestamp('missing.csv', raw_dir=self.tmp)
        )

    def test_missing_or_malformed_metadata_returns_none(self):
        self.assertIsNone(
            snapshot_metadata.get_snapshot_timestamp('a.csv', raw_dir=self.tmp)
        )
        with open(
            snapshot_metadata.metadata_path(self.tmp), 'w', encoding='utf-8'
        ) as fh:
            fh.write('{not valid json')
        self.assertIsNone(
            snapshot_metadata.get_snapshot_timestamp('a.csv', raw_dir=self.tmp)
        )

    def test_merge_metadata_keeps_newest_timestamp_per_dataset(self):
        origin = {
            'version': 1,
            'updated_at': '2026-12-29T04:32:27.209333Z',
            'datasets': {
                'espn_injuries.csv': '2026-12-29T03:16:09.898833Z',
                'nba_api_players.csv': '2026-12-28T07:49:09.700859Z',
            },
        }
        local = {
            'version': 1,
            'updated_at': '2026-12-29T02:08:00.590021Z',
            'datasets': {
                'nba_api_players.csv': '2026-12-29T02:08:00.590021Z',
                'nba_api_game_logs.csv': '2026-12-29T02:08:00.590021Z',
            },
        }
        merged = snapshot_metadata.merge_metadata_payloads(origin, local)
        self.assertEqual(
            merged['datasets'],
            {
                'espn_injuries.csv': '2026-12-29T03:16:09.898833Z',
                'nba_api_game_logs.csv': '2026-12-29T02:08:00.590021Z',
                'nba_api_players.csv': '2026-12-29T02:08:00.590021Z',
            },
        )
        self.assertEqual(merged['updated_at'], '2026-12-29T04:32:27.209333Z')

    def test_merge_driver_cli_writes_merged_ours(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ours = os.path.join(self.tmp, 'ours.json')
        theirs = os.path.join(self.tmp, 'theirs.json')
        base = os.path.join(self.tmp, 'base.json')
        with open(base, 'w', encoding='utf-8') as fh:
            json.dump({'datasets': {}}, fh)
        with open(ours, 'w', encoding='utf-8') as fh:
            json.dump({
                'version': 1,
                'updated_at': '2026-12-29T04:00:00Z',
                'datasets': {'espn_injuries.csv': '2026-12-29T03:00:00Z'},
            }, fh)
        with open(theirs, 'w', encoding='utf-8') as fh:
            json.dump({
                'version': 1,
                'updated_at': '2026-12-29T02:00:00Z',
                'datasets': {
                    'espn_injuries.csv': '2026-12-28T01:00:00Z',
                    'nba_api_players.csv': '2026-12-29T02:00:00Z',
                },
            }, fh)
        script = os.path.join(repo_root, 'scripts', 'merge_snapshot_metadata.py')
        result = subprocess.run(
            [sys.executable, script, base, ours, theirs],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(ours, 'r', encoding='utf-8') as fh:
            merged = json.load(fh)
        self.assertEqual(
            merged['datasets']['espn_injuries.csv'],
            '2026-12-29T03:00:00Z',
        )
        self.assertEqual(
            merged['datasets']['nba_api_players.csv'],
            '2026-12-29T02:00:00Z',
        )

    def test_cache_health_uses_recorded_timestamp_not_checkout_mtime(self):
        path = os.path.join(self.tmp, 'nba_api_advanced.csv')
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write('TEAM_NAME\nBoston Celtics\n')
        # A fresh checkout sets mtime to now, but the committed snapshot is old.
        old = datetime.now(timezone.utc) - timedelta(hours=48)
        snapshot_metadata.record_snapshots(
            ['nba_api_advanced.csv'],
            snapshot_at=old,
            raw_dir=self.tmp,
        )

        report = measure_cache_health(
            raw_dir=self.tmp,
            thresholds={'nba_api_advanced.csv': 36.0},
        )
        info = report['nba_api_advanced.csv']
        self.assertTrue(info['stale'])
        self.assertGreater(info['age_hours'], 47.0)


class TestAdvancedStatsLoaderTimestamp(unittest.TestCase):

    def setUp(self):
        self.old_cwd = os.getcwd()
        self.tmp = tempfile.mkdtemp()
        self.raw = os.path.join(self.tmp, 'data', 'raw')
        os.makedirs(self.raw)
        os.chdir(self.tmp)

    def tearDown(self):
        os.chdir(self.old_cwd)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_load_advanced_stats_uses_metadata_and_fails_closed_without_it(self):
        pd.DataFrame({
            'TEAM_NAME': ['Boston Celtics'],
            'GP': [25],
        }).to_csv(os.path.join(self.raw, 'nba_api_advanced.csv'), index=False)
        recorded = pd.Timestamp('2026-12-24T12:00:00Z')
        snapshot_metadata.record_snapshots(
            ['nba_api_advanced.csv'],
            snapshot_at=recorded,
            raw_dir=self.raw,
        )

        df = main._load_advanced_stats()
        self.assertEqual(pd.Timestamp(df['snapshot_at'].iloc[0]), recorded)

        os.remove(snapshot_metadata.metadata_path(self.raw))
        df_no_meta = main._load_advanced_stats()
        # File mtime (now, after checkout) must not masquerade as freshness.
        self.assertNotIn('snapshot_at', df_no_meta.columns)


class TestPlayerStatsCacheTimestamp(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.raw = os.path.join(self.tmp, 'raw')
        os.makedirs(self.raw)
        pd.DataFrame({
            'PLAYER_NAME': ['Test Player'],
            'GP': [20],
            'PTS': [200],
            'REB': [50],
            'AST': [40],
            'STL': [10],
            'BLK': [5],
            'FGA': [150],
            'FGM': [75],
            'FTA': [40],
            'FTM': [30],
            'TOV': [20],
        }).to_csv(os.path.join(self.raw, 'nba_api_players.csv'), index=False)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _load_with_data_dir(self, data_dir):
        engine = PlayerRatingEngine.__new__(PlayerRatingEngine)
        engine.season = '2026-27'
        engine.player_stats_as_of = None
        engine.player_stats_source = None
        with patch('processing.player_rating.DATA_DIR', data_dir):
            return engine, engine._load_player_stats()

    def test_player_stats_cache_uses_recorded_snapshot_or_none(self):
        recorded = pd.Timestamp.now(tz='UTC')
        snapshot_metadata.record_snapshots(
            ['nba_api_players.csv'],
            snapshot_at=recorded,
            raw_dir=self.raw,
        )
        engine, df = self._load_with_data_dir(self.tmp)
        self.assertFalse(df.empty)
        self.assertEqual(engine.player_stats_as_of, recorded)
        self.assertEqual(engine.player_stats_source, 'cache')

        os.remove(snapshot_metadata.metadata_path(self.raw))
        engine_no_meta, df_no_meta = self._load_with_data_dir(self.tmp)
        self.assertFalse(df_no_meta.empty)
        # Fresh checkout mtime must not become an invented player timestamp.
        self.assertIsNone(engine_no_meta.player_stats_as_of)
        self.assertEqual(engine_no_meta.player_stats_source, 'cache')

    def test_stale_player_cache_does_not_call_nba_api(self):
        old = pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=8)
        snapshot_metadata.record_snapshots(
            ['nba_api_players.csv'],
            snapshot_at=old,
            raw_dir=self.raw,
        )
        with patch(
            'nba_api.stats.endpoints.leaguedashplayerstats.LeagueDashPlayerStats',
            side_effect=AssertionError('cloud must not call stats.nba.com'),
        ):
            engine, df = self._load_with_data_dir(self.tmp)
        self.assertFalse(df.empty)
        self.assertEqual(engine.player_stats_as_of, old)
        self.assertEqual(engine.player_stats_source, 'cache')


class TestInjuryCollectorMetadata(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_live_injury_fetch_records_snapshot_metadata(self):
        collector = ESPNCollector()
        payload = {
            'injuries': [{
                'displayName': 'Boston Celtics',
                'injuries': [{
                    'athlete': {'displayName': 'Test Player'},
                    'status': 'Out',
                    'details': {'detail': 'Knee'},
                }],
            }]
        }
        with patch.object(collector, '_get', return_value=payload), \
                patch.object(collector, '_resolve_raw_dir', return_value=self.tmp):
            df = collector.get_injuries()
        self.assertEqual(len(df), 1)
        snap = snapshot_metadata.get_snapshot_timestamp(
            'espn_injuries.csv', raw_dir=self.tmp
        )
        self.assertIsNotNone(snap)


class TestRefreshCliAndWorkflow(unittest.TestCase):

    def test_refresh_cli_accepts_ci_safe_and_local_only_flags(self):
        with patch.object(main, 'cmd_refresh') as mock_refresh, \
                patch.object(sys, 'argv', ['main.py', 'refresh', '--skip-advanced-stats']):
            main.main()
        args = mock_refresh.call_args[0][0]
        self.assertTrue(args.skip_advanced_stats)
        self.assertFalse(args.advanced_stats_only)

        with patch.object(main, 'cmd_refresh') as mock_refresh, \
                patch.object(sys, 'argv', ['main.py', 'refresh', '--advanced-stats-only']):
            main.main()
        args = mock_refresh.call_args[0][0]
        self.assertTrue(args.advanced_stats_only)
        self.assertFalse(args.skip_advanced_stats)

    def test_github_workflow_skips_blocked_nba_api_refresh(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        workflow = os.path.join(
            repo_root, '.github', 'workflows', 'daily_nba_refresh.yml'
        )
        with open(workflow, 'r', encoding='utf-8') as fh:
            content = fh.read()
        self.assertIn('python main.py refresh --skip-advanced-stats', content)
        self.assertIn('git add data/raw/ data/derived/', content)
        self.assertIn('pushed=0', content)
        self.assertIn('git pull --rebase --autostash origin main', content)

        alerts = os.path.join(repo_root, '.github', 'workflows', 'nba_alerts.yml')
        with open(alerts, 'r', encoding='utf-8') as fh:
            alerts_content = fh.read()
        self.assertIn('pushed=0', alerts_content)
        self.assertIn('git pull --rebase --autostash origin main', alerts_content)

        self.assertIn('merge.snapshot-meta.driver', content)
        self.assertIn('merge.snapshot-meta.driver', alerts_content)

        attributes = os.path.join(repo_root, '.gitattributes')
        with open(attributes, 'r', encoding='utf-8') as fh:
            attributes_content = fh.read()
        self.assertIn(
            'data/raw/cache_snapshot_meta.json merge=snapshot-meta',
            attributes_content,
        )
        self.assertIn(
            'data/raw/espn_boxscore_meta.json merge=snapshot-meta',
            attributes_content,
        )

        script = os.path.join(repo_root, 'scripts', 'local_nba_refresh.ps1')
        with open(script, 'r', encoding='utf-8') as fh:
            script_content = fh.read()
        self.assertIn('--advanced-stats-only', script_content)
        self.assertIn('cache_snapshot_meta.json', script_content)
        self.assertIn('merge.snapshot-meta.driver', script_content)
        self.assertLess(
            script_content.index("'pull', '--rebase', '--autostash', 'origin', 'main'"),
            script_content.index("'main.py', 'refresh', '--advanced-stats-only'"),
        )


if __name__ == '__main__':
    unittest.main()
