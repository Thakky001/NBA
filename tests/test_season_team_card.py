"""Tests for the web-only full-season team summary card."""

import unittest

import pandas as pd

from app_helpers import (
    render_season_team_card,
    select_season_team_profile,
)
from processing.feature_engineering import FeatureEngineer


class TestTeamSeasonProfileFromGameLogs(unittest.TestCase):

    def setUp(self):
        self.logs = pd.DataFrame({
            'date': [
                '2025-11-10',
                '2026-10-25',
                '2026-11-01',
                '2026-11-05',
                '2026-11-10',
            ],
            'home_team': [
                'Chicago Bulls',
                'Chicago Bulls',
                'Boston Celtics',
                'Chicago Bulls',
                'Chicago Bulls',
            ],
            'away_team': [
                'Atlanta Hawks',
                'Atlanta Hawks',
                'Chicago Bulls',
                'Miami Heat',
                'New York Knicks',
            ],
            'home_score': [100, 110, 115, 120, 99],
            'away_score': [95, 100, 105, 110, 101],
            'season_type': [2, 2, 2, 2, 2],
        })
        self.fe = FeatureEngineer(self.logs)

    def test_current_season_profile_before_date(self):
        profile = self.fe.get_team_season_profile(
            'Chicago Bulls', before_date='2026-11-08'
        )
        self.assertEqual(profile['wins'], 2)
        self.assertEqual(profile['losses'], 1)
        self.assertEqual(profile['games_played'], 3)
        self.assertAlmostEqual(profile['avg_points_scored'], 111.7)
        self.assertAlmostEqual(profile['avg_points_allowed'], 108.3)
        self.assertEqual(profile['source'], 'game logs')

    def test_future_games_are_excluded(self):
        profile = self.fe.get_team_season_profile(
            'Chicago Bulls', before_date='2026-11-01'
        )
        self.assertEqual(profile['wins'], 1)
        self.assertEqual(profile['losses'], 0)

    def test_prior_season_and_missing_team_return_no_profile(self):
        profile = self.fe.get_team_season_profile(
            'Chicago Bulls', before_date='2026-10-01'
        )
        self.assertIsNone(profile)
        self.assertIsNone(self.fe.get_team_season_profile('Orlando Magic'))

    def test_alias_resolves_to_canonical_team(self):
        logs = pd.DataFrame({
            'date': ['2026-11-01', '2026-11-03'],
            'home_team': ['Los Angeles Clippers', 'Boston Celtics'],
            'away_team': ['Boston Celtics', 'Los Angeles Clippers'],
            'home_score': [110, 100],
            'away_score': [100, 105],
            'season_type': [2, 2],
        })
        fe = FeatureEngineer(logs)
        self.assertEqual(
            fe.get_team_season_profile('LA Clippers'),
            fe.get_team_season_profile('Los Angeles Clippers'),
        )


class TestSeasonProfileSourceSelection(unittest.TestCase):

    @staticmethod
    def _logs_profile(games=3):
        return {
            'wins': 2,
            'losses': games - 2,
            'games_played': games,
            'avg_points_scored': 111.7,
            'avg_points_allowed': 108.3,
            'source': 'game logs',
        }

    @staticmethod
    def _standings(games=3):
        return pd.DataFrame({
            'team': ['Chicago Bulls'],
            'wins': [games - 1],
            'losses': [1],
            'points_for': [games * 112.0],
            'points_against': [games * 107.0],
        })

    def test_equal_game_count_prefers_game_logs(self):
        profile = select_season_team_profile(
            'Chicago Bulls', self._logs_profile(3), self._standings(3)
        )
        self.assertEqual(profile['source'], 'game logs')
        self.assertAlmostEqual(profile['avg_points_scored'], 111.7)

    def test_espn_with_more_games_replaces_game_logs(self):
        profile = select_season_team_profile(
            'Chicago Bulls', self._logs_profile(3), self._standings(4)
        )
        self.assertEqual(profile['source'], 'ESPN standings')
        self.assertEqual(profile['wins'], 3)
        self.assertEqual(profile['losses'], 1)
        self.assertEqual(profile['games_played'], 4)
        self.assertAlmostEqual(profile['avg_points_scored'], 112.0)
        self.assertAlmostEqual(profile['avg_points_allowed'], 107.0)

    def test_missing_game_logs_uses_espn(self):
        profile = select_season_team_profile(
            'Chicago Bulls', None, self._standings(5)
        )
        self.assertEqual(profile['source'], 'ESPN standings')
        self.assertEqual(profile['games_played'], 5)

    def test_missing_espn_keeps_game_logs(self):
        profile = select_season_team_profile(
            'Chicago Bulls', self._logs_profile(3), pd.DataFrame()
        )
        self.assertEqual(profile['source'], 'game logs')

    def test_invalid_standings_values_are_ignored(self):
        standings = pd.DataFrame({
            'team': ['Chicago Bulls'],
            'wins': [10],
            'losses': [5],
            'points_for': [None],
            'points_against': [1500],
        })
        profile = select_season_team_profile(
            'Chicago Bulls', self._logs_profile(3), standings
        )
        self.assertEqual(profile['source'], 'game logs')
        self.assertIsNone(select_season_team_profile(
            'Chicago Bulls', None, standings
        ))

    def test_missing_from_both_sources_returns_none(self):
        self.assertIsNone(select_season_team_profile(
            'Orlando Magic', None, self._standings(3)
        ))


class TestSeasonTeamCardRendering(unittest.TestCase):

    def test_renders_three_thai_chips_and_source_tooltip(self):
        logs_profile = {
            'wins': 13,
            'losses': 18,
            'games_played': 31,
            'avg_points_scored': 115.6,
            'avg_points_allowed': 118.7,
            'source': 'game logs',
        }
        espn_profile = {
            'wins': 18,
            'losses': 13,
            'games_played': 31,
            'avg_points_scored': 112.4,
            'avg_points_allowed': 110.1,
            'source': 'ESPN standings',
        }
        html = render_season_team_card(
            'Chicago Bulls', 'Atlanta Hawks', logs_profile, espn_profile
        )
        self.assertIn('ฤดูกาล 13-18', html)
        self.assertIn('ทำได้ 115.6', html)
        self.assertIn('เสีย 118.7', html)
        self.assertIn('ฤดูกาล 18-13', html)
        self.assertIn('ทำได้ 112.4', html)
        self.assertIn('เสีย 110.1', html)
        self.assertIn('title="ที่มา: game logs"', html)
        self.assertIn('title="ที่มา: ESPN standings"', html)

    def test_missing_profiles_still_render_card_with_dashes(self):
        html = render_season_team_card(
            'Chicago Bulls', 'Atlanta Hawks', None, None
        )
        self.assertIn('team-form-grid', html)
        self.assertEqual(html.count('ฤดูกาล —'), 2)
        self.assertEqual(html.count('ทำได้ —'), 2)
        self.assertEqual(html.count('เสีย —'), 2)
        self.assertNotIn('0-0', html)
        self.assertNotIn('114.5', html)
        self.assertIn('title="ไม่พบข้อมูลสถิติฤดูกาล"', html)

    def test_team_names_are_html_escaped(self):
        html = render_season_team_card(
            '<b>Home</b>', '<script>Away</script>', None, None
        )
        self.assertNotIn('<script>', html)
        self.assertIn('&lt;script&gt;Away&lt;/script&gt;', html)


if __name__ == '__main__':
    unittest.main()
