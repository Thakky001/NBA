"""Unit tests for Telegram notification bot and pre-game alert runner."""

import os
import unittest
from unittest.mock import patch, MagicMock

import requests

from notifications.telegram_bot import TelegramNotifier
from run_alerts import (
    load_alerted_ledger,
    save_alerted_ledger,
    mark_games_alerted,
    is_game_already_alerted,
    format_game_card,
    summarize_publication,
)


class TestTelegramAlerts(unittest.TestCase):
    """Test suite verifying Telegram notifier and pre-game card formatting."""

    def test_split_message_short(self):
        """Short message below 3,800 chars remains a single chunk."""
        text = "Hello NBA!"
        chunks = TelegramNotifier.split_message(text, max_chunk_size=3800)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], text)

    def test_split_message_exceeding_telegram_limit(self):
        """Long message exceeding 4,096 chars splits into valid chunks <= 3800 chars."""
        # Create a message of 5,000 chars with multiple lines
        lines = [f"Game line {i:03d} - Detailed analytical stats and projection" for i in range(100)]
        long_text = "\n".join(lines)
        self.assertGreater(len(long_text), 4096)

        chunks = TelegramNotifier.split_message(long_text, max_chunk_size=3800)
        self.assertGreater(len(chunks), 1)

        # Every chunk must be strictly <= 3800 characters
        for idx, chunk in enumerate(chunks):
            self.assertLessEqual(
                len(chunk),
                3800,
                f"Chunk {idx} length {len(chunk)} exceeds safe limit 3800"
            )

        # Recombined text must contain all lines
        recombined = "\n".join(chunks)
        self.assertEqual(len(recombined.split("\n")), len(lines))

    def test_is_configured(self):
        """is_configured checks both token and chat_id."""
        bot_empty = TelegramNotifier(bot_token="", chat_id="")
        self.assertFalse(bot_empty.is_configured)

        bot_ready = TelegramNotifier(bot_token="123456:ABC-DEF", chat_id="987654321")
        self.assertTrue(bot_ready.is_configured)

    def test_send_message_unconfigured_fails_safely(self):
        """send_message returns False safely without crashing if credentials missing."""
        bot = TelegramNotifier(bot_token="", chat_id="")
        result = bot.send_message("Test")
        self.assertFalse(result)

    @patch('requests.post')
    def test_send_message_mock_success(self, mock_post):
        """send_message makes expected POST request to Telegram API."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.status_code = 200
        mock_post.return_value = mock_resp

        bot = TelegramNotifier(bot_token="fake_token", chat_id="fake_chat")
        result = bot.send_message("<b>NBA Matchup Alert</b>")
        self.assertTrue(result)
        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        self.assertIn("https://api.telegram.org/botfake_token/sendMessage", args[0])
        self.assertEqual(kwargs['json']['chat_id'], "fake_chat")
        self.assertIn("NBA Matchup Alert", kwargs['json']['text'])

    @patch('requests.post')
    def test_send_message_retries_connection_reset_and_succeeds(self, mock_post):
        """Transient ConnectionResetError is retried within the same cycle."""
        ok_resp = MagicMock()
        ok_resp.ok = True
        ok_resp.status_code = 200
        reset = requests.exceptions.ConnectionError(
            ConnectionResetError(104, 'Connection reset by peer')
        )
        mock_post.side_effect = [reset, ok_resp]

        bot = TelegramNotifier(
            bot_token="fake_token", chat_id="fake_chat",
            max_attempts=3, retry_delay=0,
        )
        result = bot.send_message("<b>NBA Matchup Alert</b>")

        self.assertTrue(result)
        self.assertEqual(mock_post.call_count, 2)

    @patch('requests.post')
    def test_send_message_exhausts_retries_on_network_error(self, mock_post):
        """Persistent network failure returns False after max_attempts."""
        mock_post.side_effect = requests.exceptions.ConnectionError(
            ConnectionResetError(104, 'Connection reset by peer')
        )

        bot = TelegramNotifier(
            bot_token="fake_token", chat_id="fake_chat",
            max_attempts=3, retry_delay=0,
        )
        result = bot.send_message("<b>NBA Matchup Alert</b>")

        self.assertFalse(result)
        self.assertEqual(mock_post.call_count, 3)

    @patch('requests.post')
    def test_send_message_does_not_retry_permanent_400(self, mock_post):
        """A 400 parse error is permanent and must not be retried."""
        bad_resp = MagicMock()
        bad_resp.ok = False
        bad_resp.status_code = 400
        bad_resp.text = "Bad Request: can't parse entities"
        mock_post.return_value = bad_resp

        bot = TelegramNotifier(
            bot_token="fake_token", chat_id="fake_chat",
            max_attempts=3, retry_delay=0,
        )
        result = bot.send_message("<b>broken")

        self.assertFalse(result)
        self.assertEqual(mock_post.call_count, 1)

    @patch('requests.post')
    def test_send_message_retries_502_then_succeeds(self, mock_post):
        """Telegram 5xx responses are retried."""
        bad_resp = MagicMock()
        bad_resp.ok = False
        bad_resp.status_code = 502
        bad_resp.text = "Bad Gateway"
        ok_resp = MagicMock()
        ok_resp.ok = True
        ok_resp.status_code = 200
        mock_post.side_effect = [bad_resp, ok_resp]

        bot = TelegramNotifier(
            bot_token="fake_token", chat_id="fake_chat",
            max_attempts=3, retry_delay=0,
        )
        result = bot.send_message("<b>NBA Matchup Alert</b>")

        self.assertTrue(result)
        self.assertEqual(mock_post.call_count, 2)

    def test_format_game_card_output(self):
        """format_game_card builds clean HTML with expected badges and info."""
        mock_analysis = {
            'spread': {
                'recommendation': 'STRONG HOME',
                'cover_edge': 3.5,
                'win_prob': 0.65,
                'ev': 0.12,
                'kelly_quarter': 0.03,
                'features': {
                    'spread_line': -4.5,
                    'home_injuries': ['Player A (OUT)'],
                    'away_injuries': ['Player B (GTD)']
                }
            },
            'over_under': {
                'recommendation': 'NEUTRAL',
                'features': {
                    'over_under_line': 225.0
                }
            }
        }
        mock_game_info = {
            'home_team': 'Boston Celtics',
            'away_team': 'Miami Heat',
            'thai_time': '07:30',
            'venue': 'TD Garden'
        }
        mock_odds = {
            'totals': {
                'draftkings': {'over': 224.5, 'under': 225.5}
            }
        }

        card = format_game_card(mock_analysis, mock_game_info, mock_odds)
        self.assertIn("MIA @ BOS", card)
        self.assertIn("07:30", card)
        self.assertIn("ต่อ Boston Celtics (-4.5)", card)
        self.assertIn("+EV", card)
        self.assertIn("Kelly", card)

    def test_format_game_card_market_clash_filter(self):
        """Policy B for spread; STRONG O/U is sent, clash adds a warning."""
        mock_analysis = {
            'is_market_clash': True,
            'spread': {
                'recommendation': 'STRONG HOME',
                'cover_edge': 5.0,
                'win_prob': 0.70,
                'ev': 0.20,
                'kelly_quarter': 0.05,
                'features': {'spread_line': -4.5}
            },
            'over_under': {
                'recommendation': 'STRONG OVER',
                'total_edge': 6.0,
                'win_prob': 0.68,
                'ev': 0.18,
                'kelly_quarter': 0.04,
                'features': {'over_under_line': 225.0}
            }
        }
        mock_game_info = {
            'home_team': 'Boston Celtics',
            'away_team': 'Miami Heat',
            'thai_time': '07:30',
        }
        card = format_game_card(mock_analysis, mock_game_info)
        self.assertIn('ต่อ Boston Celtics', card)
        self.assertIn('สูง (มั่นใจมาก)', card)
        self.assertIn('ตลาดสวนทาง', card)
        self.assertNotIn('ข้าม (PASS', card)

    def test_format_game_card_capital_preservation_filter(self):
        """Policy B: CAPITAL_PRESERVATION also sends the pick with a warning."""
        mock_analysis = {
            'is_market_clash': False,
            'line_movement': {
                'verdict': 'CAPITAL_PRESERVATION',
                'analysis': 'Line moved against heavy public money'
            },
            'spread': {
                'recommendation': 'STRONG HOME',
                'cover_edge': 4.0,
                'features': {'spread_line': -3.5}
            },
            'over_under': {
                'recommendation': 'NEUTRAL',
                'features': {'over_under_line': 220.0}
            }
        }
        mock_game_info = {
            'home_team': 'Los Angeles Lakers',
            'away_team': 'Golden State Warriors',
            'thai_time': '10:00',
        }
        card = format_game_card(mock_analysis, mock_game_info)
        self.assertIn('ต่อ Los Angeles Lakers', card)
        self.assertIn('ตลาดสวนทาง', card)
        self.assertNotIn('ข้าม (PASS', card)

    def test_format_game_card_move_conflict_still_sends_spread_pick(self):
        """A per-market MOVE_CONFLICT must not hide a STRONG spread pick."""
        mock_analysis = {
            'spread': {
                'recommendation': 'STRONG AWAY',
                'cover_edge': 3.5,
                'win_prob': 0.61,
                'line_movement': {'verdict': 'MOVE_CONFLICT'},
                'features': {'spread_line': -2.5}
            },
            'over_under': {
                'recommendation': 'LEAN OVER',
                'total_edge': 3.0,
                'win_prob': 0.53,
                'line_movement': {'verdict': 'MOVE_CONFLICT'},
                'features': {'over_under_line': 210.5}
            }
        }
        mock_game_info = {
            'home_team': 'Orlando Magic',
            'away_team': 'Detroit Pistons',
            'thai_time': '06:35',
        }
        card = format_game_card(mock_analysis, mock_game_info)
        self.assertIn('Detroit Pistons (+2.5)', card)
        # O/U LEAN is shadow-only: it must not appear as a sent pick.
        self.assertNotIn('สูง (น่าสนใจ)', card)
        self.assertNotIn('สูง/ต่ำ', card)
        self.assertIn('ตลาดสวนทาง', card)
        self.assertNotIn('ข้าม (PASS', card)

    def test_alerted_ledger_roundtrip(self):
        """Marking games as alerted persists and is_game_already_alerted checks accurately."""
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tmp:
            tmp_path = tmp.name

        try:
            with patch('run_alerts.ALERT_LEDGER_PATH', tmp_path):
                date_str = "2099-01-01"
                test_gid = "test_game_999"

                # Initially false in fresh ledger
                self.assertFalse(is_game_already_alerted(date_str, test_gid))

                # Mark alerted
                mark_games_alerted(date_str, [test_gid])
                self.assertTrue(is_game_already_alerted(date_str, test_gid))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_summarize_publication_flags_stale_suppression(self):
        """A stale veto surfaces its reason and freshness detail for the notice."""
        analysis = {
            'spread': {
                'recommendation': 'NEUTRAL',
                'decision': {'suppressed_reason': 'SUPPRESSED_STALE_DATA'},
                'features': {'data_freshness_detail': 'Latest game in logs is 45.1 hours old'},
            },
            'over_under': {
                'recommendation': 'NEUTRAL',
                'decision': {'suppressed_reason': 'SUPPRESSED_STALE_DATA'},
            },
        }
        summary = summarize_publication(analysis)
        self.assertFalse(summary['is_published'])
        self.assertIn('SUPPRESSED_STALE_DATA', summary['reasons'])
        self.assertIn('45.1 hours old', summary['freshness_detail'])

    def test_summarize_publication_detects_published_pick(self):
        analysis = {
            'spread': {
                'recommendation': 'STRONG HOME',
                'cover_edge': 3.0,
                'win_prob': 0.6,
                'features': {},
            },
            'over_under': {'recommendation': 'NEUTRAL', 'features': {}},
        }
        summary = summarize_publication(analysis)
        self.assertTrue(summary['is_published'])
        self.assertEqual(summary['reasons'], [])

    def test_default_dashboard_url_when_env_blank_or_unset(self):
        import importlib
        import run_alerts
        with patch.dict(os.environ, {'STREAMLIT_APP_URL': ''}, clear=False):
            importlib.reload(run_alerts)
            self.assertEqual(run_alerts.DEFAULT_DASHBOARD_URL, 'https://courtiqvip.streamlit.app/')
        importlib.reload(run_alerts)


if __name__ == '__main__':
    unittest.main()
