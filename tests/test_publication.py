"""Tests for the central publication gate (Policy B) and published stats."""

import os
import unittest
from unittest.mock import patch

import pandas as pd

from analysis.publication import (
    DEFAULT_OU_PUBLISH_MODE,
    ou_publish_mode,
    resolve_analysis,
    resolve_market,
    resolve_row,
)
from analysis.prediction_tracker import (
    calculate_track_record,
    ensure_published_columns,
    grade_finished_games,
    record_slate_predictions,
)


class TestPublicationGate(unittest.TestCase):
    def test_clean_pick_is_published(self):
        gate = resolve_market({
            'recommendation': 'STRONG HOME',
            'line_movement': {'verdict': 'CONFIRMED_ALIGNED'},
        })
        self.assertTrue(gate['is_published'])
        self.assertEqual(gate['published_recommendation'], 'STRONG HOME')
        self.assertFalse(gate['clash'])
        self.assertIsNone(gate['publish_reason'])

    def test_clash_pick_is_published_with_warning_flag(self):
        gate = resolve_market({
            'recommendation': 'STRONG AWAY',
            'line_movement': {'verdict': 'MOVE_CONFLICT'},
        })
        self.assertTrue(gate['is_published'])
        self.assertTrue(gate['clash'])
        self.assertEqual(gate['published_recommendation'], 'STRONG AWAY')
        self.assertIsNone(gate['publish_reason'])

    def test_legacy_gate_blocks_clash(self):
        gate = resolve_market(
            {'recommendation': 'STRONG AWAY', 'line_movement': {'verdict': 'MOVE_CONFLICT'}},
            block_on_clash=True,
        )
        self.assertFalse(gate['is_published'])
        self.assertEqual(gate['published_recommendation'], 'PASS')
        self.assertEqual(gate['publish_reason'], 'MARKET_CLASH_MOVE_CONFLICT')

    def test_global_clash_marks_both_markets(self):
        analysis = {
            'is_market_clash': True,
            'spread': {'recommendation': 'LEAN HOME'},
            'over_under': {'recommendation': 'STRONG OVER'},
        }
        gates = resolve_analysis(analysis, ou_mode='all')
        self.assertTrue(gates['global_clash'])
        self.assertTrue(gates['spread']['clash'])
        self.assertTrue(gates['over_under']['clash'])
        # Policy B still publishes both.
        self.assertTrue(gates['spread']['is_published'])
        self.assertTrue(gates['over_under']['is_published'])

    def test_ou_mode_strong_only_shadows_lean(self):
        gates = resolve_analysis(
            {'over_under': {'recommendation': 'LEAN OVER'}},
            ou_mode='strong_only',
        )
        ou = gates['over_under']
        self.assertFalse(ou['is_published'])
        self.assertEqual(ou['published_recommendation'], 'NEUTRAL')
        self.assertEqual(ou['publish_reason'], 'LEAN_SHADOW_ONLY')
        self.assertEqual(ou['model_recommendation'], 'LEAN OVER')

    def test_ou_mode_strong_only_publishes_strong(self):
        gates = resolve_analysis(
            {'over_under': {'recommendation': 'STRONG UNDER'}},
            ou_mode='strong_only',
        )
        self.assertTrue(gates['over_under']['is_published'])
        self.assertEqual(gates['over_under']['published_recommendation'], 'STRONG UNDER')

    def test_ou_mode_all_restores_policy_b(self):
        gates = resolve_analysis(
            {'over_under': {'recommendation': 'LEAN OVER'}},
            ou_mode='all',
        )
        self.assertTrue(gates['over_under']['is_published'])

    def test_ou_mode_off_shadows_every_total(self):
        gates = resolve_analysis(
            {'over_under': {'recommendation': 'STRONG OVER'}},
            ou_mode='off',
        )
        ou = gates['over_under']
        self.assertFalse(ou['is_published'])
        self.assertEqual(ou['publish_reason'], 'MARKET_PUBLISH_DISABLED')

    def test_ou_publish_mode_env(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('OU_PUBLISH_MODE', None)
            self.assertEqual(ou_publish_mode(), DEFAULT_OU_PUBLISH_MODE)
        with patch.dict(os.environ, {'OU_PUBLISH_MODE': 'all'}, clear=False):
            self.assertEqual(ou_publish_mode(), 'all')
        with patch.dict(os.environ, {'OU_PUBLISH_MODE': 'nonsense'}, clear=False):
            self.assertEqual(ou_publish_mode(), DEFAULT_OU_PUBLISH_MODE)

    def test_neutral_is_not_a_pick(self):
        gate = resolve_market({'recommendation': 'NEUTRAL'})
        self.assertFalse(gate['is_published'])
        self.assertEqual(gate['published_recommendation'], 'NEUTRAL')
        self.assertEqual(gate['publish_reason'], 'NEUTRAL')

    def test_det_orl_regression(self):
        """DET @ ORL 2026-11-25: MOVE_CONFLICT on both markets.

        Under Policy B the pick is sent; under the legacy gate it was a PASS.
        """
        row = pd.Series({
            'sp_recommendation': 'STRONG AWAY',
            'sp_verdict': 'MOVE_CONFLICT',
            'ou_recommendation': 'LEAN OVER',
            'ou_verdict': 'MOVE_CONFLICT',
        })
        legacy_sp = resolve_row(row, 'sp', block_on_clash=True)
        legacy_ou = resolve_row(row, 'ou', block_on_clash=True)
        self.assertFalse(legacy_sp['is_published'])
        self.assertEqual(legacy_sp['published_recommendation'], 'PASS')
        self.assertFalse(legacy_ou['is_published'])
        self.assertEqual(legacy_ou['published_recommendation'], 'PASS')

        new_sp = resolve_row(row, 'sp', block_on_clash=False)
        new_ou = resolve_row(row, 'ou', block_on_clash=False)
        self.assertTrue(new_sp['is_published'])
        self.assertEqual(new_sp['published_recommendation'], 'STRONG AWAY')
        self.assertTrue(new_sp['clash'])
        self.assertTrue(new_ou['is_published'])
        self.assertTrue(new_ou['clash'])

    def test_ensure_published_columns_uses_policy_b(self):
        df = pd.DataFrame([
            {
                'game_id': '1', 'status': 'GRADED',
                'spread_line': -2.5, 'total_line': 210.5,
                'actual_margin': 5.0, 'actual_total': 212.0,
                'sp_recommendation': 'STRONG AWAY', 'sp_verdict': 'MOVE_CONFLICT',
                'ou_recommendation': 'LEAN OVER', 'ou_verdict': 'MOVE_CONFLICT',
                'sp_result': 'LOSS', 'ou_result': 'WIN',
            },
            {
                'game_id': '2', 'status': 'GRADED',
                'spread_line': -3.0, 'total_line': 220.0,
                'actual_margin': 7.0, 'actual_total': 225.0,
                'sp_recommendation': 'STRONG HOME', 'sp_verdict': 'CONFIRMED_ALIGNED',
                'ou_recommendation': 'LEAN OVER', 'ou_verdict': 'STABLE_MODEL',
                'sp_result': 'WIN', 'ou_result': 'WIN',
            },
        ])
        out = ensure_published_columns(df, derive=True)

        # Policy B: a clash pick is still published and graded for real.
        self.assertTrue(bool(out.loc[0, 'sp_is_published']))
        self.assertEqual(out.loc[0, 'sp_published_recommendation'], 'STRONG AWAY')
        self.assertEqual(out.loc[0, 'sp_published_result'], 'LOSS')
        self.assertTrue(bool(out.loc[0, 'ou_is_published']))
        self.assertEqual(out.loc[0, 'ou_published_result'], 'WIN')
        self.assertTrue(bool(out.loc[0, 'sp_clash_flag']))
        # Clean row published -> graded from actual score
        self.assertTrue(bool(out.loc[1, 'sp_is_published']))
        self.assertEqual(out.loc[1, 'sp_published_result'], 'WIN')
        self.assertEqual(out.loc[1, 'ou_published_result'], 'WIN')
        self.assertFalse(bool(out.loc[1, 'sp_clash_flag']))

    def test_legacy_pass_rows_are_migrated_to_actual_pick(self):
        """A stored PASS must be replaced by the real pick under Policy B."""
        df = pd.DataFrame([{
            'game_id': '1', 'status': 'GRADED',
            'spread_line': -2.5, 'total_line': 210.5,
            'actual_margin': 5.0, 'actual_total': 212.0,
            'sp_recommendation': 'STRONG AWAY', 'sp_verdict': 'MOVE_CONFLICT',
            'ou_recommendation': 'LEAN OVER', 'ou_verdict': 'MOVE_CONFLICT',
            'sp_result': 'LOSS', 'ou_result': 'WIN',
            'sp_is_published': False, 'sp_publish_reason': 'MARKET_CLASH_MOVE_CONFLICT',
            'sp_published_recommendation': 'PASS', 'sp_published_result': 'SKIPPED',
            'sp_clash_flag': True,
            'ou_is_published': False, 'ou_publish_reason': 'MARKET_CLASH_MOVE_CONFLICT',
            'ou_published_recommendation': 'PASS', 'ou_published_result': 'SKIPPED',
            'ou_clash_flag': True,
        }])
        out = ensure_published_columns(df, derive=True)
        self.assertEqual(out.loc[0, 'sp_published_recommendation'], 'STRONG AWAY')
        self.assertTrue(bool(out.loc[0, 'sp_is_published']))
        self.assertTrue(pd.isna(out.loc[0, 'sp_publish_reason']))
        self.assertEqual(out.loc[0, 'sp_published_result'], 'LOSS')
        self.assertEqual(out.loc[0, 'ou_published_recommendation'], 'LEAN OVER')
        self.assertEqual(out.loc[0, 'ou_published_result'], 'WIN')
        self.assertTrue(bool(out.loc[0, 'sp_clash_flag']))

    def test_track_record_clash_slices(self):
        df = pd.DataFrame([
            {
                'status': 'GRADED',
                'sp_recommendation': 'STRONG HOME', 'sp_result': 'WIN',
                'sp_is_published': True, 'sp_published_recommendation': 'STRONG HOME',
                'sp_published_result': 'WIN', 'sp_clash_flag': False,
                'ou_recommendation': 'NEUTRAL', 'ou_result': 'SKIPPED',
                'ou_is_published': False, 'ou_published_recommendation': 'NEUTRAL',
                'ou_published_result': 'SKIPPED', 'ou_clash_flag': False,
            },
            {
                'status': 'GRADED',
                'sp_recommendation': 'STRONG AWAY', 'sp_result': 'WIN',
                'sp_is_published': True, 'sp_published_recommendation': 'STRONG AWAY',
                'sp_published_result': 'WIN', 'sp_clash_flag': True,
                'ou_recommendation': 'LEAN OVER', 'ou_result': 'LOSS',
                'ou_is_published': True, 'ou_published_recommendation': 'LEAN OVER',
                'ou_published_result': 'LOSS', 'ou_clash_flag': True,
            },
        ])
        all_stats = calculate_track_record(df, published_only=True, clash_filter='all')
        non_clash = calculate_track_record(df, published_only=True, clash_filter='exclude')
        only_clash = calculate_track_record(df, published_only=True, clash_filter='only')

        self.assertEqual(all_stats['overall']['bets'], 3)
        self.assertEqual(all_stats['overall']['wins'], 2)
        self.assertEqual(all_stats['overall']['losses'], 1)

        self.assertEqual(non_clash['overall']['bets'], 1)
        self.assertEqual(non_clash['overall']['wins'], 1)

        self.assertEqual(only_clash['overall']['bets'], 2)
        self.assertEqual(only_clash['overall']['wins'], 1)
        self.assertEqual(only_clash['overall']['losses'], 1)

    def test_alert_shadows_lean_ou_but_keeps_spread(self):
        from datetime import datetime, timezone, timedelta

        now_thai = datetime.now(timezone(timedelta(hours=7)))
        today_str = now_thai.strftime('%Y-%m-%d')

        scoreboard = pd.DataFrame([{
            'game_id': 'G_CLASH',
            'home_team': 'Orlando Magic',
            'away_team': 'Detroit Pistons',
            'status': 'STATUS_SCHEDULED',
            'spread': -2.5,
            'over_under': 210.5,
        }])
        analysis = {
            'spread': {
                'recommendation': 'STRONG AWAY', 'cover_edge': 3.0,
                'win_prob': 0.61, 'line_movement': {'verdict': 'MOVE_CONFLICT'},
                'decision': {'is_actionable': True},
            },
            'over_under': {
                'recommendation': 'LEAN OVER', 'total_edge': 2.5,
                'win_prob': 0.53, 'line_movement': {'verdict': 'MOVE_CONFLICT'},
                'decision': {'is_actionable': False},
            },
            'resolved_context': {
                'game_id': 'G_CLASH', 'home_team': 'Orlando Magic',
                'away_team': 'Detroit Pistons', 'spread_line': -2.5,
                'total_line': 210.5, 'forecast_as_of': '2026-11-25T23:35:50Z',
            },
            'features': {},
        }

        with patch('analysis.prediction_tracker.load_ledger', return_value=pd.DataFrame()):
            with patch('analysis.prediction_tracker.save_ledger') as mock_save:
                count = record_slate_predictions(
                    today_str, scoreboard, None,
                    force=True,
                    precomputed_analyses={'G_CLASH': analysis},
                    record_source='alert',
                    published_at='2026-11-25T23:36:00Z',
                )
        self.assertEqual(count, 1)
        row = mock_save.call_args[0][0].iloc[0]
        self.assertTrue(bool(row['sp_is_published']))
        self.assertEqual(row['sp_published_recommendation'], 'STRONG AWAY')
        self.assertTrue(bool(row['sp_clash_flag']))
        self.assertTrue(bool(row['sp_is_actionable']))
        # O/U LEAN is shadow-only: raw rec is kept, published layer is NEUTRAL.
        self.assertEqual(row['ou_recommendation'], 'LEAN OVER')
        self.assertFalse(bool(row['ou_is_published']))
        self.assertEqual(row['ou_published_recommendation'], 'NEUTRAL')
        self.assertEqual(row['ou_publish_reason'], 'LEAN_SHADOW_ONLY')
        self.assertTrue(bool(row['ou_clash_flag']))
        self.assertFalse(bool(row['ou_is_actionable']))
        self.assertEqual(row['record_source'], 'alert')
        self.assertEqual(row['published_at'], '2026-11-25T23:36:00Z')

    def test_alert_publishes_strong_ou_when_no_spread_pick(self):
        from datetime import datetime, timezone, timedelta

        now_thai = datetime.now(timezone(timedelta(hours=7)))
        today_str = now_thai.strftime('%Y-%m-%d')

        scoreboard = pd.DataFrame([{
            'game_id': 'G_OU_ONLY',
            'home_team': 'Los Angeles Lakers',
            'away_team': 'Golden State Warriors',
            'status': 'STATUS_SCHEDULED',
            'spread': -3.5,
            'over_under': 220.0,
        }])
        analysis = {
            'spread': {
                'recommendation': 'NEUTRAL', 'cover_edge': 0.0,
                'win_prob': 0.5, 'decision': {'is_actionable': False},
            },
            'over_under': {
                'recommendation': 'STRONG UNDER', 'total_edge': -4.0,
                'win_prob': 0.62, 'decision': {'is_actionable': True},
            },
            'resolved_context': {
                'game_id': 'G_OU_ONLY', 'home_team': 'Los Angeles Lakers',
                'away_team': 'Golden State Warriors', 'spread_line': -3.5,
                'total_line': 220.0, 'forecast_as_of': '2026-11-25T23:35:50Z',
            },
            'features': {},
        }

        with patch('analysis.prediction_tracker.load_ledger', return_value=pd.DataFrame()):
            with patch('analysis.prediction_tracker.save_ledger') as mock_save:
                count = record_slate_predictions(
                    today_str, scoreboard, None,
                    force=True,
                    precomputed_analyses={'G_OU_ONLY': analysis},
                    record_source='alert',
                    published_at='2026-11-25T23:36:00Z',
                )
        self.assertEqual(count, 1)
        row = mock_save.call_args[0][0].iloc[0]
        # STRONG O/U is sent to users; only LEAN is shadowed.
        self.assertEqual(row['ou_recommendation'], 'STRONG UNDER')
        self.assertTrue(bool(row['ou_is_published']))
        self.assertEqual(row['ou_published_recommendation'], 'STRONG UNDER')
        self.assertIsNone(row['ou_publish_reason'])
        self.assertTrue(bool(row['ou_is_actionable']))
        self.assertFalse(bool(row['sp_is_published']))

    def test_ensure_published_columns_preserves_shadow_ou(self):
        df = pd.DataFrame([{
            'game_id': '1', 'status': 'GRADED',
            'spread_line': -2.5, 'total_line': 210.5,
            'actual_margin': 5.0, 'actual_total': 212.0,
            'sp_recommendation': 'STRONG HOME', 'sp_result': 'WIN',
            'ou_recommendation': 'LEAN OVER', 'ou_result': 'WIN',
            'sp_is_published': True, 'sp_published_recommendation': 'STRONG HOME',
            'sp_published_result': 'WIN', 'sp_clash_flag': False,
            'ou_is_published': False, 'ou_published_recommendation': 'NEUTRAL',
            'ou_publish_reason': 'LEAN_SHADOW_ONLY', 'ou_clash_flag': False,
            'ou_published_result': 'SKIPPED',
        }])
        out = ensure_published_columns(df, derive=True)
        # A stored shadow row must not be re-published by the migration path.
        self.assertFalse(bool(out.loc[0, 'ou_is_published']))
        self.assertEqual(out.loc[0, 'ou_published_recommendation'], 'NEUTRAL')
        self.assertEqual(out.loc[0, 'ou_publish_reason'], 'LEAN_SHADOW_ONLY')
        self.assertEqual(out.loc[0, 'ou_published_result'], 'SKIPPED')
        self.assertTrue(bool(out.loc[0, 'sp_is_published']))

    def test_grading_fills_published_result_for_clash_pick(self):
        scoreboard = pd.DataFrame([
            {'game_id': 'G1', 'status': 'STATUS_FINAL', 'home_score': 106, 'away_score': 113},
        ])
        ledger = pd.DataFrame([{
            'game_id': 'G1', 'date': '2026-11-25', 'status': 'PENDING',
            'home_team': 'Orlando Magic', 'away_team': 'Detroit Pistons',
            'spread_line': -2.5, 'total_line': 210.5,
            'sp_recommendation': 'STRONG AWAY', 'sp_verdict': 'MOVE_CONFLICT',
            'ou_recommendation': 'LEAN OVER', 'ou_verdict': 'MOVE_CONFLICT',
            'sp_is_published': True, 'sp_published_recommendation': 'STRONG AWAY',
            'sp_clash_flag': True,
            'ou_is_published': True, 'ou_published_recommendation': 'LEAN OVER',
            'ou_clash_flag': True,
            'sp_model_is_actionable': True, 'ou_model_is_actionable': False,
            'sp_is_actionable': True, 'ou_is_actionable': False,
            'ou_result': None, 'sp_result': None, 'verdict_result': None,
        }])

        with patch('analysis.prediction_tracker.load_ledger', return_value=ledger):
            with patch('analysis.prediction_tracker.save_ledger') as mock_save:
                graded = grade_finished_games(scoreboard)
        self.assertEqual(graded, 1)
        saved = mock_save.call_args[0][0]
        self.assertEqual(saved.at[0, 'sp_published_result'], 'WIN')   # away +2.5 covers
        self.assertEqual(saved.at[0, 'ou_published_result'], 'WIN')   # 219 > 210.5
        self.assertEqual(saved.at[0, 'sp_result'], 'WIN')
        self.assertEqual(saved.at[0, 'ou_result'], 'WIN')


if __name__ == '__main__':
    unittest.main()
