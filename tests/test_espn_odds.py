"""Tests for the keyless ESPN core odds primary source."""

import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from collectors.odds_collector import OddsCollector


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text

    def json(self):
        return self._payload


ESPN_ITEM_100 = {
    "provider": {"id": "100", "name": "Draft Kings"},
    "details": "ATL -2.5",
    "spread": -2.5,
    "overUnder": 219.5,
    "overOdds": -107.0,
    "underOdds": -113.0,
    "homeTeamOdds": {"spreadOdds": -109.0},
    "awayTeamOdds": {"spreadOdds": -111.0},
}


class TestEspnOddsCollector(unittest.TestCase):
    def setUp(self):
        OddsCollector.reset_circuit_breaker()

    def tearDown(self):
        OddsCollector.reset_circuit_breaker()

    def test_espn_core_odds_is_primary_and_parses_prices(self):
        listing = {
            "items": [
                {"$ref": "http://sports.core.api.espn.com/v2/odds/100?lang=en&region=us"},
                {"$ref": "http://sports.core.api.espn.com/v2/odds/200?lang=en&region=us"},
            ]
        }
        seen = []

        def fake_get(url, headers=None, timeout=10):
            seen.append(url)
            if "/odds/100" in url:
                return FakeResponse(200, ESPN_ITEM_100)
            if "/odds/200" in url:
                raise AssertionError("In-play provider 200 must never be fetched")
            return FakeResponse(200, listing)

        collector = OddsCollector()
        with patch("collectors.odds_collector.requests.get", side_effect=fake_get):
            odds = collector.get_game_odds("Atlanta Hawks", "Detroit Pistons", game_id="401910172")

        self.assertEqual(len(seen), 2)
        self.assertEqual(odds["provider"], "ESPN:Draft Kings")
        self.assertEqual(
            odds["spreads"]["Draft Kings"],
            {
                "home": -2.5,
                "away": 2.5,
                "home_price": -109.0,
                "away_price": -111.0,
            },
        )
        self.assertEqual(
            odds["totals"]["Draft Kings"],
            {
                "over": 219.5,
                "under": 219.5,
                "over_price": -107.0,
                "under_price": -113.0,
            },
        )
        c_spread, c_total = collector.get_consensus_lines(odds)
        self.assertEqual((c_spread, c_total), (-2.5, 219.5))

    def test_espn_in_play_provider_is_ignored(self):
        listing = {
            "items": [
                {"$ref": "http://sports.core.api.espn.com/v2/odds/200?lang=en&region=us"},
            ]
        }
        seen = []

        def fake_get(url, headers=None, timeout=10):
            seen.append(url)
            return FakeResponse(200, listing)

        collector = OddsCollector()
        collector._fetch_all_odds = lambda: []
        with patch("collectors.odds_collector.requests.get", side_effect=fake_get):
            odds = collector.get_game_odds("Atlanta Hawks", "Detroit Pistons", game_id="401910172")

        self.assertEqual(len(seen), 1)  # listing only; provider 200 skipped
        self.assertEqual(odds, {"spreads": {}, "totals": {}})

    def test_compute_game_analysis_and_ledger_carry_odds_provider(self):
        from analysis.prediction_tracker import (
            compute_game_analysis,
            record_slate_predictions,
        )

        class FakeOddsColl:
            def __init__(self):
                self.calls = []

            def get_game_odds(self, home, away, game_id=None):
                self.calls.append((home, away, game_id))
                return {
                    "spreads": {
                        "Draft Kings": {
                            "home": -4.5,
                            "away": 4.5,
                            "home_price": -110.0,
                            "away_price": -110.0,
                        }
                    },
                    "totals": {
                        "Draft Kings": {
                            "over": 220.0,
                            "under": 220.0,
                            "over_price": -110.0,
                            "under_price": -110.0,
                        }
                    },
                    "provider": "ESPN:Draft Kings",
                }

            def get_consensus_lines(self, odds_data):
                return -4.5, 220.0

        mock_analyzer = MagicMock()
        mock_analyzer.full_matchup_analysis.return_value = {
            "spread": {"recommendation": "STRONG HOME", "cover_edge": 3.5, "win_prob": 0.58, "projected_margin": 5.0},
            "over_under": {"recommendation": "STRONG OVER", "total_edge": 2.5, "win_prob": 0.54, "projected_total": 225.0},
            "features": {"dq_stale_data": False},
        }
        game = {
            "game_id": "GID123",
            "home_team": "Boston Celtics",
            "away_team": "Miami Heat",
            "spread": -4.5,
            "over_under": 220.0,
        }
        odds_coll = FakeOddsColl()
        analysis = compute_game_analysis(
            game, mock_analyzer, odds_coll=odds_coll, forecast_as_of="2026-12-24T00:00:00Z"
        )
        self.assertEqual(odds_coll.calls, [("Boston Celtics", "Miami Heat", "GID123")])
        ctx = analysis["resolved_context"]
        self.assertEqual(ctx["odds_provider"], "ESPN:Draft Kings")
        self.assertEqual(ctx["spread_odds"], [-110.0, -110.0])
        self.assertEqual(ctx["total_odds"], [-110.0, -110.0])

        captured = {}

        def fake_save(df):
            captured["df"] = df.copy()
            return True

        with patch("analysis.prediction_tracker.load_ledger", return_value=pd.DataFrame()):
            with patch("analysis.prediction_tracker.save_ledger", side_effect=fake_save):
                count = record_slate_predictions(
                    "2026-11-15",
                    pd.DataFrame([game]),
                    mock_analyzer,
                    force=True,
                    precomputed_analyses={"GID123": analysis},
                )
        self.assertEqual(count, 1)
        saved = captured["df"]
        self.assertIn("odds_provider", saved.columns)
        self.assertEqual(saved.iloc[0]["odds_provider"], "ESPN:Draft Kings")


if __name__ == "__main__":
    unittest.main()
