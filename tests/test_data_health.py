"""Tests for data-health logging and the automatic alert kill switch."""

import logging
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

from collectors.advanced_stats_collector import AdvancedStatsCollector
from processing.snapshot_metadata import record_snapshots
from processing.data_health import (
    CACHE_MAX_AGE_HOURS,
    evaluate_alert_kill_switch,
    log_cache_health,
    measure_cache_health,
)


def _analysis(odds=True, stale=False, missing_line=False):
    return {
        'odds_data': ({
            'spreads': {'Draft Kings': {'home': -3.0}},
            'totals': {'Draft Kings': {'over': 220.0}},
        } if odds else {'spreads': {}, 'totals': {}}),
        'spread': {
            'features': {
                'dq_stale_data': stale,
                'data_freshness': not stale,
            },
            'decision': {
                'suppressed_reason': 'SUPPRESSED_STALE_DATA' if stale else None,
            },
        },
        'over_under': {
            'features': {
                'dq_stale_data': stale,
                'data_freshness': not stale,
            },
        },
        'resolved_context': {
            'spread_line': 3.0 if not missing_line else None,
            'total_line': 220.0 if not missing_line else None,
        },
    }


class TestAlertKillSwitch(unittest.TestCase):

    def test_healthy_slate_not_tripped(self):
        analyses = {
            '1': _analysis(),
            '2': _analysis(),
            '3': _analysis(),
            '4': _analysis(),
        }
        result = evaluate_alert_kill_switch([1, 2, 3, 4], analyses)
        self.assertFalse(result['tripped'])
        self.assertEqual(result['metrics']['missing_odds_count'], 0)
        self.assertEqual(result['metrics']['stale_count'], 0)

    def test_all_missing_odds_trips(self):
        result = evaluate_alert_kill_switch(
            ['g1'], {'g1': _analysis(odds=False)}
        )
        self.assertTrue(result['tripped'])
        self.assertEqual(result['missing_odds_gids'], ['g1'])
        self.assertTrue(any('odds_missing' in r for r in result['reasons']))

    def test_half_missing_odds_trips_at_threshold(self):
        analyses = {
            '1': _analysis(),
            '2': _analysis(),
            '3': _analysis(odds=False),
            '4': _analysis(odds=False),
        }
        result = evaluate_alert_kill_switch(['1', '2', '3', '4'], analyses)
        self.assertTrue(result['tripped'])
        self.assertEqual(result['metrics']['missing_odds_ratio'], 0.5)

    def test_minority_missing_odds_does_not_trip(self):
        analyses = {'1': _analysis(odds=False), '2': _analysis(), '3': _analysis()}
        result = evaluate_alert_kill_switch(['1', '2', '3'], analyses)
        self.assertFalse(result['tripped'])
        self.assertEqual(result['missing_odds_gids'], ['1'])

    def test_stale_data_trips(self):
        analyses = {'1': _analysis(stale=True), '2': _analysis(stale=True)}
        result = evaluate_alert_kill_switch(['1', '2'], analyses)
        self.assertTrue(result['tripped'])
        self.assertTrue(any('stale_data' in r for r in result['reasons']))
        self.assertEqual(result['stale_gids'], ['1', '2'])

    def test_missing_analysis_trips(self):
        result = evaluate_alert_kill_switch(['1', '2'], {'1': _analysis()})
        self.assertTrue(result['tripped'])
        self.assertEqual(result['missing_analysis_gids'], ['2'])
        self.assertTrue(any('analysis_failed' in r for r in result['reasons']))

    def test_no_candidates_not_tripped(self):
        result = evaluate_alert_kill_switch([], {})
        self.assertFalse(result['tripped'])
        self.assertEqual(result['total_games'], 0)


class TestCacheHealth(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_measure_cache_health_marks_missing_and_stale(self):
        stale_name = next(iter(CACHE_MAX_AGE_HOURS))
        stale_path = os.path.join(self.tmp, stale_name)
        with open(stale_path, 'w', encoding='utf-8') as fh:
            fh.write('x')
        old = datetime.now(timezone.utc) - timedelta(hours=48)
        record_snapshots([stale_name], snapshot_at=old, raw_dir=self.tmp)

        report = measure_cache_health(
            raw_dir=self.tmp,
            thresholds={stale_name: 1.0, 'not_there.csv': 1.0},
        )
        self.assertTrue(report[stale_name]['exists'])
        self.assertTrue(report[stale_name]['stale'])
        self.assertGreater(report[stale_name]['age_hours'], 1.0)
        self.assertTrue(report['not_there.csv']['missing'])

    def test_missing_metadata_fails_closed_even_with_fresh_mtime(self):
        name = next(iter(CACHE_MAX_AGE_HOURS))
        path = os.path.join(self.tmp, name)
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write('x')
        os.utime(path, None)

        report = measure_cache_health(
            raw_dir=self.tmp, thresholds={name: 36.0}
        )
        info = report[name]
        self.assertTrue(info['stale'])
        self.assertTrue(info['timestamp_missing'])
        self.assertIsNone(info['age_hours'])

    def test_default_stat_snapshot_threshold_is_72h(self):
        for name in (
            'espn_recent_games.csv',
            'nba_api_advanced.csv',
            'nba_api_players.csv',
            'nba_api_game_logs.csv',
            'nba_api_four_factors.csv',
        ):
            self.assertEqual(CACHE_MAX_AGE_HOURS[name], 72.0)

        name = 'nba_api_advanced.csv'
        path = os.path.join(self.tmp, name)
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write('x')
        now = datetime.now(timezone.utc)
        record_snapshots(
            [name],
            snapshot_at=now - timedelta(hours=48),
            raw_dir=self.tmp,
        )
        report = measure_cache_health(raw_dir=self.tmp, now=now)
        self.assertFalse(report[name]['stale'])

        record_snapshots(
            [name],
            snapshot_at=now - timedelta(hours=73),
            raw_dir=self.tmp,
        )
        report = measure_cache_health(raw_dir=self.tmp, now=now)
        self.assertTrue(report[name]['stale'])

    def test_log_cache_health_warns_on_stale_and_missing(self):
        stale_name = next(iter(CACHE_MAX_AGE_HOURS))
        stale_path = os.path.join(self.tmp, stale_name)
        with open(stale_path, 'w', encoding='utf-8') as fh:
            fh.write('x')
        old = datetime.now(timezone.utc) - timedelta(hours=48)
        record_snapshots([stale_name], snapshot_at=old, raw_dir=self.tmp)
        with patch.dict(
            CACHE_MAX_AGE_HOURS,
            {stale_name: 1.0, 'missing.csv': 1.0},
            clear=True,
        ):
            with self.assertLogs('test.health', level='WARNING') as cm:
                log_cache_health(raw_dir=self.tmp, log=logging.getLogger('test.health'))
        joined = '\n'.join(cm.output)
        self.assertIn('HEALTH cache stale', joined)
        self.assertIn('HEALTH cache missing: missing.csv', joined)


class TestDraftHistoryHealthLogging(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.raw = os.path.join(self.tmp, 'raw')
        os.makedirs(self.raw)
        self.collector = AdvancedStatsCollector(season='2026-27', max_retries=1)
        self.dir_patch = patch.object(
            self.collector, '_resolve_raw_dir', return_value=self.raw
        )
        self.dir_patch.start()

    def tearDown(self):
        self.dir_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_draft_history_timeout_logs_and_uses_fallback_cache(self):
        pd.DataFrame([{
            'PERSON_ID': 1,
            'PLAYER_NAME': 'Test Rookie',
            'SEASON': '2026',
            'ROUND_NUMBER': 1,
            'ROUND_PICK': 1,
            'OVERALL_PICK': 1,
        }]).to_csv(os.path.join(self.raw, 'draft_history.csv'), index=False)

        with patch.object(
            self.collector, '_retry_call', side_effect=TimeoutError('timed out')
        ):
            with self.assertLogs(
                'collectors.advanced_stats_collector', level='WARNING'
            ) as cm:
                df = self.collector.fetch_draft_history()

        self.assertEqual(len(df), 1)
        joined = '\n'.join(cm.output)
        self.assertIn('HEALTH draft_history timeout', joined)
        self.assertIn('HEALTH draft_history using cached fallback', joined)


class TestRunAlertsKillSwitchIntegration(unittest.TestCase):

    def _scoreboard(self):
        now_thai = datetime.now(timezone.utc) + timedelta(hours=7)
        tip = now_thai + timedelta(minutes=15)
        return pd.DataFrame([{
            'game_id': 'g-kill',
            'status': 'STATUS_SCHEDULED',
            'away_team': 'Boston Celtics',
            'home_team': 'Miami Heat',
            'thai_datetime': pd.Timestamp(tip),
            'thai_time': tip.strftime('%H:%M'),
        }])

    def test_kill_switch_blocks_dispatch_and_ledger(self):
        import run_alerts

        fake_espn = MagicMock()
        fake_espn.get_scoreboard_by_thai_date.return_value = self._scoreboard()
        fake_espn.get_scheduled_slate_dates.return_value = set()

        bad_analysis = _analysis(odds=False)
        with patch('run_alerts.ESPNCollector', return_value=fake_espn), \
             patch('run_alerts.OddsCollector', return_value=MagicMock()), \
             patch('run_alerts.TelegramNotifier', return_value=MagicMock()), \
             patch('run_alerts.grade_finished_games', return_value=0), \
             patch('run_alerts.load_ledger', return_value=pd.DataFrame()), \
             patch('run_alerts.archive_daily_snapshot', return_value=[]), \
             patch('run_alerts.DataMerger') as mock_merger, \
             patch('run_alerts.FeatureEngineer'), \
             patch('run_alerts.TrendAnalyzer'), \
             patch('run_alerts.get_historical_residuals', return_value=(None, None)), \
             patch('run_alerts.compute_game_analysis', return_value=bad_analysis), \
             patch('run_alerts.log_cache_health', return_value={}), \
             patch('run_alerts.format_game_card') as mock_card, \
             patch('collectors.rotowire_collector.RotoWireCollector.get_todays_lineups', return_value={}):
            mock_merger.return_value.load_all_games.return_value = pd.DataFrame()
            with self.assertLogs('nba_alerts', level='ERROR') as cm:
                dispatched = run_alerts.run_alert_cycle(
                    target_date_str='2026-12-26', force=True
                )

        self.assertEqual(dispatched, 0)
        mock_card.assert_not_called()
        self.assertTrue(
            any('AUTO KILL SWITCH TRIPPED' in line for line in cm.output)
        )


if __name__ == '__main__':
    unittest.main()
