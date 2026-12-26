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

    def test_app_compat_call_survives_old_collector_signature(self):
        from app_helpers import fetch_game_odds_compat

        class OldCollector:
            def __init__(self):
                self.calls = []

            def get_game_odds(self, home_team, away_team):
                self.calls.append((home_team, away_team))
                return {"spreads": {}, "totals": {}}

        old = OldCollector()
        result = fetch_game_odds_compat(
            old, "Boston Celtics", "Miami Heat", "401910187"
        )
        self.assertEqual(result, {"spreads": {}, "totals": {}})
        self.assertEqual(old.calls, [("Boston Celtics", "Miami Heat")])

        class NewCollector:
            def __init__(self):
                self.calls = []

            def get_game_odds(self, home_team, away_team, game_id=None):
                self.calls.append((home_team, away_team, game_id))
                return {"spreads": {}, "totals": {}}

        new = NewCollector()
        fetch_game_odds_compat(new, "Boston Celtics", "Miami Heat", "401910187")
        self.assertEqual(
            new.calls, [("Boston Celtics", "Miami Heat", "401910187")]
        )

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


def _espn_event(game_id, home_name, away_name):
    return {
        "id": game_id,
        "competitions": [{
            "competitors": [
                {"homeAway": "home", "team": {"displayName": home_name}},
                {"homeAway": "away", "team": {"displayName": away_name}},
            ]
        }],
    }


class TestEspnGameIdLookupByDate(unittest.TestCase):
    def setUp(self):
        OddsCollector.reset_circuit_breaker()

    def tearDown(self):
        OddsCollector.reset_circuit_breaker()

    def test_find_espn_game_id_supports_explicit_slate_date(self):
        from collectors.odds_collector import ESPN_SCOREBOARD_URL

        board = {"events": [_espn_event("401910200", "LA Clippers", "Boston Celtics")]}
        seen = []

        def fake_get(url, headers=None, timeout=10):
            seen.append(url)
            return FakeResponse(200, board)

        collector = OddsCollector()
        with patch("collectors.odds_collector.requests.get", side_effect=fake_get):
            gid = collector._find_espn_game_id(
                "Los Angeles Clippers", "Boston Celtics", game_date="2026-12-27"
            )
            second = collector._find_espn_game_id(
                "LA Clippers", "Boston Celtics", game_date="20261227"
            )

        self.assertEqual(gid, "401910200")
        self.assertEqual(second, "401910200")
        self.assertEqual(seen, [f"{ESPN_SCOREBOARD_URL}?dates=20261227"])

    def test_get_game_odds_resolves_game_id_by_date_when_none_passed(self):
        board = {"events": [_espn_event("401910200", "LA Clippers", "Boston Celtics")]}
        listing = {
            "items": [
                {"$ref": "http://sports.core.api.espn.com/v2/odds/100?lang=en&region=us"},
            ]
        }
        seen = []

        def fake_get(url, headers=None, timeout=10):
            seen.append(url)
            if "site.api.espn.com" in url:
                return FakeResponse(200, board)
            if "/odds/100" in url:
                return FakeResponse(200, ESPN_ITEM_100)
            return FakeResponse(200, listing)

        collector = OddsCollector()
        with patch("collectors.odds_collector.requests.get", side_effect=fake_get):
            odds = collector.get_game_odds(
                "LA Clippers", "Boston Celtics", game_date="2026-12-27"
            )

        self.assertEqual(odds["provider"], "ESPN:Draft Kings")
        self.assertEqual(odds["spreads"]["Draft Kings"]["home"], -2.5)
        self.assertTrue(any("site.api.espn.com" in u and "dates=20261227" in u for u in seen))
        self.assertTrue(
            any("/events/401910200/competitions/401910200/odds" in u for u in seen)
        )


class TestMainMatchupOddsWiring(unittest.TestCase):
    def test_resolve_matchup_slate_date_accepts_cli_formats(self):
        import main

        self.assertEqual(main._resolve_matchup_slate_date("20261227"), "2026-12-27")
        self.assertEqual(main._resolve_matchup_slate_date("2026-12-27"), "2026-12-27")
        with self.assertRaises(ValueError):
            main._resolve_matchup_slate_date("not-a-date")

    def test_cmd_matchup_passes_slate_game_id_and_date_to_odds(self):
        import argparse
        import main

        scoreboard = pd.DataFrame([{
            "game_id": "401910999",
            "date": "2026-12-27T00:00Z",
            "home_team": "LA Clippers",
            "away_team": "Boston Celtics",
            "spread": "LAC -2.5",
            "over_under": 220.5,
        }])

        class FakeEspn:
            def __init__(self):
                self.scoreboard_calls = []

            def get_scheduled_slate_dates(self):
                return []

            def get_scoreboard(self, date=None):
                self.scoreboard_calls.append(date)
                return scoreboard

        fake_espn = FakeEspn()
        odds_calls = []

        class FakeOdds:
            def get_game_odds(self, home, away, game_id=None, game_date=None):
                odds_calls.append((home, away, game_id, game_date))
                return {
                    "spreads": {"Draft Kings": {"home": -2.5, "away": 2.5}},
                    "totals": {"Draft Kings": {"over": 220.5, "under": 220.5}},
                    "provider": "ESPN:Draft Kings",
                }

            def get_consensus_lines(self, odds_data):
                return -2.5, 220.5

        analyzer = MagicMock()
        analyzer.full_matchup_analysis.return_value = {"ok": True}
        reporter = MagicMock()
        reporter.format_matchup_report.return_value = "REPORT"
        args = argparse.Namespace(
            home_team="Los Angeles Clippers",
            away_team="Boston Celtics",
            spread=None,
            ou=None,
            date="20261227",
        )

        with patch("collectors.espn_collector.ESPNCollector", return_value=fake_espn), \
                patch("main._load_game_history", return_value=pd.DataFrame()), \
                patch("main._load_advanced_stats", return_value=None), \
                patch("processing.feature_engineering.FeatureEngineer", return_value=MagicMock()), \
                patch("analysis.trend_analyzer.TrendAnalyzer", return_value=analyzer), \
                patch("reports.game_report.GameReporter", return_value=reporter), \
                patch("collectors.odds_collector.OddsCollector", return_value=FakeOdds()), \
                patch("builtins.print") as mock_print:
            main.cmd_matchup(args)

        self.assertEqual(
            odds_calls,
            [("Los Angeles Clippers", "Boston Celtics", "401910999", "2026-12-27")],
        )
        self.assertEqual(fake_espn.scoreboard_calls, ["20261227"])
        analyzer.full_matchup_analysis.assert_called_once_with(
            home_team="Los Angeles Clippers",
            away_team="Boston Celtics",
            spread_line=-2.5,
            over_under_line=220.5,
            game_date="2026-12-27",
        )
        mock_print.assert_called_once_with("REPORT")

    def test_cmd_matchup_falls_back_to_slate_scoreboard_for_lines(self):
        import argparse
        import main

        scoreboard = pd.DataFrame([{
            "game_id": "401910999",
            "date": "2026-12-27T00:00Z",
            "home_team": "LA Clippers",
            "away_team": "Boston Celtics",
            "spread": "LAC -2.5",
            "over_under": 220.5,
        }])

        class FakeEspn:
            def get_scheduled_slate_dates(self):
                return []

            def get_scoreboard(self, date=None):
                return scoreboard

        class FakeOdds:
            def get_game_odds(self, home, away, game_id=None, game_date=None):
                return {"spreads": {}, "totals": {}}

            def get_consensus_lines(self, odds_data):
                return None, None

        analyzer = MagicMock()
        analyzer.full_matchup_analysis.return_value = {"ok": True}
        reporter = MagicMock()
        reporter.format_matchup_report.return_value = "REPORT"
        args = argparse.Namespace(
            home_team="Los Angeles Clippers",
            away_team="Boston Celtics",
            spread=None,
            ou=None,
            date="20261227",
        )

        with patch("collectors.espn_collector.ESPNCollector", return_value=FakeEspn()), \
                patch("main._load_game_history", return_value=pd.DataFrame()), \
                patch("main._load_advanced_stats", return_value=None), \
                patch("processing.feature_engineering.FeatureEngineer", return_value=MagicMock()), \
                patch("analysis.trend_analyzer.TrendAnalyzer", return_value=analyzer), \
                patch("reports.game_report.GameReporter", return_value=reporter), \
                patch("collectors.odds_collector.OddsCollector", return_value=FakeOdds()), \
                patch("builtins.print") as mock_print:
            main.cmd_matchup(args)

        self.assertEqual(
            analyzer.full_matchup_analysis.call_args.kwargs["spread_line"], -2.5
        )
        self.assertEqual(
            analyzer.full_matchup_analysis.call_args.kwargs["over_under_line"], 220.5
        )
        self.assertEqual(
            analyzer.full_matchup_analysis.call_args.kwargs["game_date"], "2026-12-27"
        )
        mock_print.assert_called_once_with("REPORT")


if __name__ == "__main__":
    unittest.main()
