"""Telegram Notification Service for NBA Analytics System."""

import os
import time
import requests
import logging
from typing import Optional, List
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class TelegramNotifier:
    """Client for dispatching rich HTML notifications to Telegram channels or users."""

    # Retry transient network/API failures inside the same alert cycle. The
    # pre-game alert window is a single cron slot per game, so a dropped
    # connection (e.g. ConnectionResetError from api.telegram.org) must not
    # silently discard the whole slate.
    TRANSIENT_STATUS_CODES = (429, 500, 502, 503, 504)

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        max_attempts: int = 3,
        retry_delay: float = 1.0,
    ):
        self.bot_token = os.getenv('TELEGRAM_BOT_TOKEN', '') if bot_token is None else bot_token
        self.chat_id = os.getenv('TELEGRAM_CHAT_ID', '') if chat_id is None else chat_id
        self.base_url = f"https://api.telegram.org/bot{self.bot_token}"
        self.max_attempts = max(1, int(max_attempts))
        self.retry_delay = max(0.0, float(retry_delay))

    @property
    def is_configured(self) -> bool:
        """Check if bot token and chat ID are configured."""
        return bool(self.bot_token and self.chat_id)

    @staticmethod
    def split_message(text: str, max_chunk_size: int = 3800) -> List[str]:
        """Split a long message into safe chunks preserving line boundaries."""
        if len(text) <= max_chunk_size:
            return [text]

        chunks = []
        lines = text.split('\n')
        current_chunk = []
        current_length = 0

        for line in lines:
            line_len = len(line) + 1
            if current_length + line_len > max_chunk_size:
                if current_chunk:
                    chunks.append('\n'.join(current_chunk))
                    current_chunk = [line]
                    current_length = line_len
                else:
                    # Single extremely long line, forced split
                    chunks.append(line[:max_chunk_size])
                    current_chunk = [line[max_chunk_size:]]
                    current_length = len(current_chunk[0]) + 1
            else:
                current_chunk.append(line)
                current_length += line_len

        if current_chunk:
            chunks.append('\n'.join(current_chunk))

        return chunks

    def send_message(
        self,
        text: str,
        parse_mode: str = 'HTML',
        disable_notification: bool = False
    ) -> bool:
        """Send formatted message to Telegram with automatic chunking.

        Args:
            text: Message body (HTML formatted)
            parse_mode: 'HTML' or 'MarkdownV2'
            disable_notification: If True, delivers silently without sound

        Returns:
            bool: True if all message chunks were delivered successfully.
        """
        if not self.is_configured:
            logger.warning("Telegram Bot Token or Chat ID not configured. Message not sent.")
            return False

        chunks = self.split_message(text, max_chunk_size=3800)
        overall_success = True

        for chunk in chunks:
            payload = {
                'chat_id': self.chat_id,
                'text': chunk,
                'parse_mode': parse_mode,
                'disable_notification': disable_notification,
                'disable_web_page_preview': True
            }
            if not self._send_chunk(payload):
                overall_success = False

        return overall_success

    def _send_chunk(self, payload: dict) -> bool:
        """POST one chunk with bounded retries for transient failures."""
        endpoint = f"{self.base_url}/sendMessage"
        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = requests.post(endpoint, json=payload, timeout=15)
                if resp.ok:
                    logger.info("Telegram message chunk dispatched successfully.")
                    return True
                status = getattr(resp, 'status_code', None)
                if status in self.TRANSIENT_STATUS_CODES and attempt < self.max_attempts:
                    delay = self.retry_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "Telegram API transient error (%s), retrying in %.1fs "
                        "(attempt %d/%d): %s",
                        status, delay, attempt, self.max_attempts, resp.text,
                    )
                    time.sleep(delay)
                    continue
                logger.error(f"Telegram API error ({status}): {resp.text}")
                return False
            except Exception as exc:
                if attempt < self.max_attempts:
                    delay = self.retry_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "Network error sending Telegram message (%s), retrying in "
                        "%.1fs (attempt %d/%d)",
                        exc, delay, attempt, self.max_attempts,
                    )
                    time.sleep(delay)
                    continue
                logger.error(f"Network error sending Telegram message: {exc}")
                return False
        return False
