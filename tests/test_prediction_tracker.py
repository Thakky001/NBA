from datetime import datetime, timezone, timedelta
import unittest
import pandas as pd
from unittest.mock import MagicMock
from analysis.prediction_tracker import (
    grade_over_under_pick,
    grade_spread_pick,
    grade_verdict_pick,
    calculate_track_record,
    record_slate_predictions,
    compute_game_analysis,
    get_historical_residuals,
    load_ledger,
    grade_finished_games
)


class TestPredictionTracker(unittest.TestCase):
    """Unit tests for prediction grading, deduplication, and track record calculation."""

    def test_grade_over_under_outcomes(self):
        # OVER tests
        self.assertEqual(grade_over_under_pick("STRONG OVER", 220.0, 225.0), 'WIN')
        self.assertEqual(grade_over_under_pick("LEAN OVER", 220.0, 215.0), 'LOSS')
        self.assertEqual(grade_over_under_pick("STRONG OVER", 220.0, 220.0), 'PUSH')

        # UNDER tests
        self.assertEqual(grade_over_under_pick("STRONG UNDER", 220.0, 215.0), 'WIN')
        self.assertEqual(grade_over_under_pick("LEAN UNDER", 220.0, 225.0), 'LOSS')
        self.assertEqual(grade_over_under_pick("STRONG UNDER", 220.0, 220.0), 'PUSH')

        # Neutral / Invalid
        self.assertEqual(grade_over_under_pick("NEUTRAL", 220.0, 225.0), 'SKIPPED')
        self.assertEqual(grade_over_under_pick(None, 220.0, 225.0), 'SKIPPED')

    def test_grade_spread_outcomes(self):
        # HOME tests (Home favored by 3.5 pts -> line is -3.5)
        # Home wins by 4: margin = +4, margin + (-3.5) = +0.5 > 0 -> WIN
        self.assertEqual(grade_spread_pick("STRONG HOME", -3.5, 4.0), 'WIN')
        # Home wins by 3: margin = +3, margin + (-3.5) = -0.5 < 0 -> LOSS
        self.assertEqual(grade_spread_pick("LEAN HOME", -3.5, 3.0), 'LOSS')
        # Home underdog by 3.5 pts -> line is +3.5
        # Home loses by 3: margin = -3, margin + 3.5 = +0.5 > 0 -> WIN
        self.assertEqual(grade_spread_pick("STRONG HOME", 3.5, -3.0), 'WIN')

        # AWAY tests
        # Home favored by 3.5 -> Away covers if home wins by <= 3
        self.assertEqual(grade_spread_pick("STRONG AWAY", -3.5, 3.0), 'WIN')
        self.assertEqual(grade_spread_pick("LEAN AWAY", -3.5, 4.0), 'LOSS')

        # Push test (Home favored by 3, wins by 3)
        self.assertEqual(grade_spread_pick("STRONG HOME", -3.0, 3.0), 'PUSH')

        # Neutral / Skipped
        self.assertEqual(grade_spread_pick("NEUTRAL", -3.5, 5.0), 'SKIPPED')
        self.assertEqual(grade_spread_pick(None, -3.5, 5.0), 'SKIPPED')

    def test_grade_verdict_outcomes(self):
        # FOLLOW_MODEL follows the recommendation
        self.assertEqual(grade_verdict_pick("FOLLOW_MODEL", "STRONG UNDER", 220.0, 210.0), 'WIN')
        self.assertEqual(grade_verdict_pick("FOLLOW_MODEL", "STRONG UNDER", 220.0, 225.0), 'LOSS')

        # CAPITAL_PRESERVATION and PASS safely skip betting
        self.assertEqual(grade_verdict_pick("CAPITAL_PRESERVATION", "STRONG UNDER", 220.0, 225.0), 'SKIPPED')
        self.assertEqual(grade_verdict_pick("PASS", "STRONG UNDER", 220.0, 215.0), 'SKIPPED')

    def test_calculate_track_record_metrics(self):
        df = pd.DataFrame([
            {'status': 'GRADED', 'ou_recommendation': 'STRONG UNDER', 'ou_result': 'WIN', 'sp_recommendation': 'LEAN HOME', 'sp_result': 'LOSS', 'verdict_result': 'WIN'},
            {'status': 'GRADED', 'ou_recommendation': 'STRONG OVER', 'ou_result': 'WIN', 'sp_recommendation': 'STRONG AWAY', 'sp_result': 'WIN', 'verdict_result': 'WIN'},
            {'status': 'GRADED', 'ou_recommendation': 'LEAN UNDER', 'ou_result': 'LOSS', 'sp_recommendation': 'NEUTRAL', 'sp_result': 'SKIPPED', 'verdict_result': 'LOSS'},
            {'status': 'GRADED', 'ou_recommendation': 'STRONG OVER', 'ou_result': 'PUSH', 'sp_recommendation': 'STRONG HOME', 'sp_result': 'WIN', 'verdict_result': 'PUSH'},
            {'status': 'PENDING', 'ou_recommendation': 'STRONG UNDER', 'ou_result': None, 'sp_recommendation': 'LEAN AWAY', 'sp_result': None, 'verdict_result': None},
        ])

        stats = calculate_track_record(df)
        self.assertEqual(stats['total_predictions'], 5)
        self.assertEqual(stats['graded_games'], 4)
        self.assertEqual(stats['pending_games'], 1)

        # Over/Under: WIN, WIN, LOSS, PUSH -> 2 wins, 1 loss, 1 push -> 2/3 = 66.7%
        ou_s = stats['over_under']
        self.assertEqual(ou_s['wins'], 2)
        self.assertEqual(ou_s['losses'], 1)
        self.assertEqual(ou_s['pushes'], 1)
        self.assertAlmostEqual(ou_s['win_rate'], 66.7, places=1)

        # Spread: LOSS, WIN, SKIPPED, WIN -> 2 wins, 1 loss, 0 pushes -> 2/3 = 66.7%
        sp_s = stats['spread']
        self.assertEqual(sp_s['wins'], 2)
        self.assertEqual(sp_s['losses'], 1)
        self.assertAlmostEqual(sp_s['win_rate'], 66.7, places=1)

        # Strong tier:
        # OU row 0: WIN (Strong)
        # OU row 1: WIN (Strong), SP row 1: WIN (Strong)
        # SP row 3: WIN (Strong), OU row 3: PUSH (Strong)
        # Total Strong: 4 wins, 0 losses, 1 push -> 100% win rate
        str_s = stats['strong']
        self.assertEqual(str_s['wins'], 4)
        self.assertEqual(str_s['losses'], 0)
        self.assertEqual(str_s['win_rate'], 100.0)

    def test_grade_finished_games_mock(self):
        # Test grading with mocked final scoreboard
        import tempfile
        import shutil
        from unittest.mock import patch

        scoreboard_mock = pd.DataFrame([
            {'game_id': '99901', 'status': 'STATUS_FINAL', 'home_score': 110, 'away_score': 100},
            {'game_id': '99902', 'status': 'STATUS_SCHEDULED', 'home_score': 0, 'away_score': 0}
        ])

        ledger_mock = pd.DataFrame([
            {
                'game_id': '99901',
                'date': '2026-10-21',
                'home_team': 'Team A',
                'away_team': 'Team B',
                'spread_line': -5.5,
                'total_line': 205.0,
                'ou_recommendation': 'STRONG OVER',
                'sp_recommendation': 'STRONG HOME',
                'ou_verdict': 'FOLLOW_MODEL',
                'home_score': None,
                'away_score': None,
                'actual_total': None,
                'actual_margin': None,
                'ou_result': None,
                'sp_result': None,
                'verdict_result': None,
                'status': 'PENDING'
            }
        ])

        with patch('analysis.prediction_tracker.load_ledger', return_value=ledger_mock):
            with patch('analysis.prediction_tracker.save_ledger') as mock_save:
                graded_count = grade_finished_games(scoreboard_mock)
                self.assertEqual(graded_count, 1)
                mock_save.assert_called_once()
                saved_df = mock_save.call_args[0][0]
                self.assertEqual(saved_df.at[0, 'status'], 'GRADED')
                self.assertEqual(saved_df.at[0, 'ou_result'], 'WIN')  # 210 > 205
                self.assertEqual(saved_df.at[0, 'sp_result'], 'WIN')  # Home margin +10 covers -5.5
                self.assertEqual(saved_df.at[0, 'verdict_result'], 'WIN')
                self.assertIn('result_available_at', saved_df.columns)
                self.assertIn('graded_at', saved_df.columns)
                self.assertFalse(pd.isna(saved_df.at[0, 'result_available_at']))
                self.assertFalse(pd.isna(saved_df.at[0, 'graded_at']))



    def test_record_slate_predictions_rejects_future_dates(self):
        """Future dates must NEVER be recorded into ledger."""
        from unittest.mock import MagicMock, patch
        from datetime import datetime, timezone, timedelta

        mock_analyzer = MagicMock()
        mock_scoreboard = pd.DataFrame([{
            'game_id': 'FUTURE_01',
            'home_team': 'Boston Celtics',
            'away_team': 'Miami Heat',
            'status': 'STATUS_SCHEDULED',
            'spread': -5.5,
            'over_under': 220.0
        }])

        # Dynamic future date (2 days ahead) to ensure test robustness over calendar time
        future_date = (datetime.now(timezone.utc) + timedelta(days=2)).strftime('%Y-%m-%d')
        count = record_slate_predictions(future_date, mock_scoreboard, mock_analyzer)
        self.assertEqual(count, 0, "Must not record predictions for future dates")
        mock_analyzer.full_matchup_analysis.assert_not_called()

    def test_record_slate_predictions_pre_game_window_filter(self):
        """Games too far in the future or already in progress must be skipped."""
        from unittest.mock import MagicMock, patch
        from datetime import datetime, timezone, timedelta

        THAI_TZ = timezone(timedelta(hours=7))
        now_thai = datetime.now(THAI_TZ)
        today_str = now_thai.strftime('%Y-%m-%d')

        # Game 1: 30 minutes away -> SHOULD be recorded
        time_30m = (now_thai + timedelta(minutes=30)).isoformat()
        # Game 2: 120 minutes away -> SHOULD be skipped (too far)
        time_120m = (now_thai + timedelta(minutes=120)).isoformat()
        # Game 3: In progress -> SHOULD be skipped
        time_live = (now_thai - timedelta(minutes=15)).isoformat()

        mock_scoreboard = pd.DataFrame([
            {'game_id': 'G_30M', 'home_team': 'BOS', 'away_team': 'MIA', 'status': 'STATUS_SCHEDULED', 'thai_datetime': time_30m, 'spread': -4.5, 'over_under': 218.0},
            {'game_id': 'G_120M', 'home_team': 'LAL', 'away_team': 'GSW', 'status': 'STATUS_SCHEDULED', 'thai_datetime': time_120m, 'spread': -2.5, 'over_under': 224.0},
            {'game_id': 'G_LIVE', 'home_team': 'NYK', 'away_team': 'BKN', 'status': 'STATUS_IN_PROGRESS', 'thai_datetime': time_live, 'spread': -6.5, 'over_under': 212.0},
        ])

        mock_analyzer = MagicMock()
        mock_analyzer.full_matchup_analysis.return_value = {
            'over_under': {'recommendation': 'STRONG OVER', 'total_edge': 3.5, 'win_prob': 0.6},
            'spread': {'recommendation': 'STRONG HOME', 'cover_edge': 2.5, 'win_prob': 0.58}
        }

        with patch('analysis.prediction_tracker.load_ledger', return_value=pd.DataFrame()):
            with patch('analysis.prediction_tracker.save_ledger') as mock_save:
                count = record_slate_predictions(today_str, mock_scoreboard, mock_analyzer, max_minutes_before=60.0)
                # Only G_30M should be recorded
                self.assertEqual(count, 1)
                mock_save.assert_called_once()
                saved_df = mock_save.call_args[0][0]
                self.assertEqual(saved_df.iloc[0]['game_id'], 'G_30M')

    def test_neutral_predictions_keep_unmasked_model_prob(self):
        """NEUTRAL rows must preserve the model's real probability for audit."""
        from unittest.mock import MagicMock, patch
        from datetime import datetime, timezone, timedelta

        THAI_TZ = timezone(timedelta(hours=7))
        now_thai = datetime.now(THAI_TZ)
        today_str = now_thai.strftime('%Y-%m-%d')
        time_30m = (now_thai + timedelta(minutes=30)).isoformat()

        mock_scoreboard = pd.DataFrame([
            {'game_id': 'G_NEUTRAL', 'home_team': 'BOS', 'away_team': 'MIA',
             'status': 'STATUS_SCHEDULED', 'thai_datetime': time_30m,
             'spread': -4.5, 'over_under': 218.0},
        ])

        mock_analyzer = MagicMock()
        mock_analyzer.full_matchup_analysis.return_value = {
            'over_under': {'recommendation': 'NEUTRAL', 'total_edge': 0.4,
                           'win_prob': 0.50, 'model_prob': 0.5731},
            'spread': {'recommendation': 'NEUTRAL', 'cover_edge': 0.6,
                       'win_prob': 0.50, 'model_prob': 0.6128},
        }

        with patch('analysis.prediction_tracker.load_ledger', return_value=pd.DataFrame()):
            with patch('analysis.prediction_tracker.save_ledger') as mock_save:
                record_slate_predictions(today_str, mock_scoreboard, mock_analyzer,
                                         max_minutes_before=60.0)
                saved_df = mock_save.call_args[0][0]
                row = saved_df.iloc[0]
                # No pick side: win_prob stays at 0.5, the real probability is
                # stored in the canonical model_prob columns.
                self.assertEqual(row['sp_win_prob'], 0.50)
                self.assertEqual(row['ou_win_prob'], 0.50)
                self.assertAlmostEqual(row['sp_model_prob'], 0.6128, places=4)
                self.assertAlmostEqual(row['ou_model_prob'], 0.5731, places=4)

    def test_load_ledger_purges_future_pending_rows(self):
        """load_ledger must auto-purge any premature future pending predictions."""
        from unittest.mock import patch

        now_thai_str = datetime.now(timezone(timedelta(hours=7))).strftime('%Y-%m-%d')
        future_str = '2099-12-31'

        mock_df = pd.DataFrame([
            {'game_id': 'P1', 'date': '2026-10-21', 'status': 'GRADED'},
            {'game_id': 'P2', 'date': future_str, 'status': 'PENDING'},  # Rogue future pending
            {'game_id': 'P3', 'date': now_thai_str, 'status': 'PENDING'},  # Today's pending -> keep
        ])

        with patch('os.path.exists', return_value=True):
            with patch('pandas.read_csv', return_value=mock_df):
                with patch('analysis.prediction_tracker.save_ledger') as mock_save:
                    loaded = load_ledger()
                    self.assertNotIn('P2', loaded['game_id'].values, "Future pending row P2 must be purged")
                    self.assertIn('P1', loaded['game_id'].values)
                    self.assertIn('P3', loaded['game_id'].values)
                    mock_save.assert_called_once()

    def test_calculate_track_record_four_distinct_subsets(self):
        """calculate_track_record must calculate strong_spread, strong_ou, lean_spread, lean_ou."""
        from analysis.prediction_tracker import get_available_ledger_dates

        mock_ledger = pd.DataFrame([
            # Game 1: Strong Spread WIN, Strong OU LOSS
            {'game_id': '1', 'date': '2026-10-22', 'status': 'GRADED', 'sp_recommendation': 'STRONG HOME', 'sp_result': 'WIN', 'ou_recommendation': 'STRONG OVER', 'ou_result': 'LOSS', 'verdict_result': 'WIN'},
            # Game 2: Strong Spread WIN, Lean OU WIN
            {'game_id': '2', 'date': '2026-10-22', 'status': 'GRADED', 'sp_recommendation': 'STRONG AWAY', 'sp_result': 'WIN', 'ou_recommendation': 'LEAN UNDER', 'ou_result': 'WIN', 'verdict_result': 'WIN'},
            # Game 3: Lean Spread LOSS, Strong OU WIN
            {'game_id': '3', 'date': '2026-10-21', 'status': 'GRADED', 'sp_recommendation': 'LEAN HOME', 'sp_result': 'LOSS', 'ou_recommendation': 'STRONG UNDER', 'ou_result': 'WIN', 'verdict_result': 'LOSS'},
            # Game 4: Lean Spread WIN, Lean OU LOSS
            {'game_id': '4', 'date': '2026-10-21', 'status': 'GRADED', 'sp_recommendation': 'LEAN AWAY', 'sp_result': 'WIN', 'ou_recommendation': 'LEAN OVER', 'ou_result': 'LOSS', 'verdict_result': 'LOSS'},
        ])

        stats = calculate_track_record(mock_ledger)

        # 1. Strong Spread: 2 wins, 0 losses -> 100% win rate
        self.assertIn('strong_spread', stats)
        self.assertEqual(stats['strong_spread']['wins'], 2)
        self.assertEqual(stats['strong_spread']['losses'], 0)
        self.assertEqual(stats['strong_spread']['win_rate'], 100.0)

        # 2. Strong OU: 1 win, 1 loss -> 50% win rate
        self.assertIn('strong_ou', stats)
        self.assertEqual(stats['strong_ou']['wins'], 1)
        self.assertEqual(stats['strong_ou']['losses'], 1)
        self.assertEqual(stats['strong_ou']['win_rate'], 50.0)

        # 3. Lean Spread: 1 win, 1 loss -> 50% win rate
        self.assertIn('lean_spread', stats)
        self.assertEqual(stats['lean_spread']['wins'], 1)
        self.assertEqual(stats['lean_spread']['losses'], 1)
        self.assertEqual(stats['lean_spread']['win_rate'], 50.0)

        # 4. Lean OU: 1 win, 1 loss -> 50% win rate
        self.assertIn('lean_ou', stats)
        self.assertEqual(stats['lean_ou']['wins'], 1)
        self.assertEqual(stats['lean_ou']['losses'], 1)
        self.assertEqual(stats['lean_ou']['win_rate'], 50.0)

        # 5. Dates helper
        dates = get_available_ledger_dates(mock_ledger)
        self.assertEqual(dates, ['2026-10-22', '2026-10-21'])

    def test_phase2_schema_and_actionable_pick_probability(self):
        """Phase 2.2 & 2.3: Verify ledger schema includes new columns and pick_prob != 0.50 for actionable picks."""
        from analysis.prediction_tracker import LEDGER_COLUMNS
        expected_cols = [
            'sp_pick_side', 'sp_pick_prob', 'sp_anchor_line', 'sp_current_line',
            'sp_edge_vs_open', 'sp_edge_vs_current', 'sp_is_actionable', 'sp_suppressed_reason',
            'ou_pick_side', 'ou_pick_prob', 'ou_anchor_line', 'ou_current_line',
            'ou_edge_vs_open', 'ou_edge_vs_current', 'ou_is_actionable', 'ou_suppressed_reason',
            'gate_version', 'data_quality_flags',
            'result_available_at', 'graded_at'
        ]
        for col in expected_cols:
            self.assertIn(col, LEDGER_COLUMNS)

        from analysis.recommendation import decide_pick
        decision = decide_pick(
            market_type='spread',
            current_line=-3.5,
            projected_val=7.5,
            edge=4.0,
            fair_prob=0.62,
            data_quality_flags={'home_games_played': 20, 'away_games_played': 20}
        )
        self.assertTrue(decision['is_actionable'])
        self.assertNotEqual(decision['pick_prob'], 0.50)
        self.assertEqual(decision['pick_side'], 'HOME')
        self.assertEqual(decision['recommendation'], 'STRONG HOME')

        # Away pick should record away probability, not home probability
        decision_away = decide_pick(
            market_type='spread',
            current_line=-3.5,
            projected_val=-8.0,
            edge=-4.5,
            fair_prob=0.36,
            data_quality_flags={'home_games_played': 20, 'away_games_played': 20}
        )
        self.assertTrue(decision_away['is_actionable'])
        self.assertEqual(decision_away['pick_side'], 'AWAY')
        self.assertGreater(decision_away['pick_prob'], 0.50)
        self.assertEqual(decision_away['recommendation'], 'STRONG AWAY')

    def test_compute_game_analysis_and_precomputed_unification(self):
        """Test compute_game_analysis encapsulates analysis and record_slate_predictions reuses it."""
        from unittest.mock import MagicMock, patch

        mock_analyzer = MagicMock()
        mock_analyzer.full_matchup_analysis.return_value = {
            'spread': {'recommendation': 'STRONG HOME', 'cover_edge': 3.5, 'win_prob': 0.58, 'projected_margin': 5.0},
            'over_under': {'recommendation': 'LEAN OVER', 'total_edge': 2.5, 'win_prob': 0.54, 'projected_total': 225.0},
            'features': {'dq_stale_data': False}
        }

        game = {
            'game_id': 'TEST_G1',
            'home_team': 'Boston Celtics',
            'away_team': 'Miami Heat',
            'spread': -4.5,
            'over_under': 220.0
        }

        # 1. compute_game_analysis runs cleanly
        analysis = compute_game_analysis(game, mock_analyzer, forecast_as_of='2026-11-15T12:00:00Z')
        self.assertIn('resolved_context', analysis)
        self.assertEqual(analysis['resolved_context']['home_team'], 'Boston Celtics')
        self.assertEqual(analysis['resolved_context']['spread_line'], -4.5)
        self.assertEqual(analysis['resolved_context']['total_line'], 220.0)

        # 2. record_slate_predictions reuses precomputed analysis without duplicate full_matchup_analysis call
        mock_analyzer.reset_mock()
        scoreboard = pd.DataFrame([game])
        with patch('analysis.prediction_tracker.load_ledger', return_value=pd.DataFrame()):
            with patch('analysis.prediction_tracker.save_ledger'):
                count, analyses_dict = record_slate_predictions(
                    '2026-11-15',
                    scoreboard,
                    mock_analyzer,
                    force=True,
                    precomputed_analyses={'TEST_G1': analysis},
                    return_analyses=True
                )
                self.assertEqual(count, 1)
                self.assertIn('TEST_G1', analyses_dict)
                # full_matchup_analysis was NOT called again!
                mock_analyzer.full_matchup_analysis.assert_not_called()

if __name__ == '__main__':
    unittest.main()
