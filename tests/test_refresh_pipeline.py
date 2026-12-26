"""Tests for the CLI game-history refresh pipeline."""

import os
import shutil
import tempfile
import unittest
from datetime import datetime, time as dtime, timedelta, timezone
from unittest.mock import MagicMock

import pandas as pd

import main
from processing.data_merger import DataMerger


class TestLoadGameHistoryRefresh(unittest.TestCase):

    def setUp(self):
        self.old_cwd = os.getcwd()
        self.tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.tmp, 'data', 'raw'))
        os.chdir(self.tmp)
        self.merger = DataMerger()

    def tearDown(self):
        os.chdir(self.old_cwd)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_cache(self, df, mtime_hours_ago):
        path = os.path.join(self.tmp, 'data', 'raw', 'espn_recent_games.csv')
        df.to_csv(path, index=False)
        old = datetime.now(timezone.utc) - timedelta(hours=mtime_hours_ago)
        os.utime(path, (old.timestamp(), old.timestamp()))
        return path

    def test_incremental_anchor_ignores_future_scheduled_rows(self):
        today_slate = self.merger._us_slate_today()
        finished_slate = today_slate - timedelta(days=3)
        finished_dt = datetime.combine(
            finished_slate + timedelta(days=1), dtime(3, 30), tzinfo=timezone.utc
        )
        future_slate = today_slate + timedelta(days=2)
        future_dt = datetime.combine(
            future_slate + timedelta(days=1), dtime(0, 0), tzinfo=timezone.utc
        )
        cached = pd.DataFrame([
            {
                'game_id': 'old-final',
                'date': finished_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
                'status': 'STATUS_FINAL',
                'season_type': 2,
                'home_team': 'Boston Celtics',
                'away_team': 'Miami Heat',
                'home_score': 110,
                'away_score': 100,
            },
            {
                'game_id': 'future-scheduled',
                'date': future_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
                'status': 'STATUS_SCHEDULED',
                'season_type': 2,
                'home_team': 'Boston Celtics',
                'away_team': 'New York Knicks',
                'home_score': 0,
                'away_score': 0,
            },
        ])
        path = self._write_cache(cached, mtime_hours_ago=12)

        new_dt = datetime.combine(
            (today_slate - timedelta(days=2)) + timedelta(days=1),
            dtime(0, 30),
            tzinfo=timezone.utc,
        )
        fetched = pd.DataFrame([{
            'game_id': 'new-final',
            'date': new_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'status': 'STATUS_FINAL',
            'season_type': 2,
            'home_team': 'Los Angeles Lakers',
            'away_team': 'Golden State Warriors',
            'home_score': 121,
            'away_score': 118,
        }])
        fake_espn = MagicMock()
        fake_espn.get_scoreboard_range.return_value = fetched

        unified = main._load_game_history(fake_espn)

        args = fake_espn.get_scoreboard_range.call_args.args
        # Anchor is fetched_slate anchor: finished_slate - 1 day, not the
        # future scheduled row's date.
        self.assertEqual(args[0], (finished_slate - timedelta(days=1)).strftime('%Y%m%d'))
        self.assertEqual(args[1], today_slate.strftime('%Y%m%d'))
        saved = pd.read_csv(path)
        self.assertIn('new-final', set(saved['game_id']))
        self.assertIn('new-final', set(unified['game_id']))

    def test_no_new_games_does_not_touch_cache_mtime(self):
        today_slate = self.merger._us_slate_today()
        stale_slate = today_slate - timedelta(days=2)
        stale_dt = datetime.combine(
            stale_slate + timedelta(days=1), dtime(0, 30), tzinfo=timezone.utc
        )
        cached = pd.DataFrame([{
            'game_id': 'stale-scheduled',
            'date': stale_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'status': 'STATUS_SCHEDULED',
            'season_type': 2,
            'home_team': 'Boston Celtics',
            'away_team': 'Miami Heat',
            'home_score': 0,
            'away_score': 0,
        }])
        path = self._write_cache(cached, mtime_hours_ago=12)
        before = os.path.getmtime(path)

        fake_espn = MagicMock()
        fake_espn.get_scoreboard_range.return_value = pd.DataFrame()
        main._load_game_history(fake_espn)

        self.assertEqual(os.path.getmtime(path), before)


if __name__ == '__main__':
    unittest.main()
