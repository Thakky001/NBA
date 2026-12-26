import os
import re
import time
import logging
from typing import Dict, Optional, Tuple, Any, List
import requests
import pandas as pd

logger = logging.getLogger(__name__)

# Keyless ESPN core odds feed. Each game exposes provider items such as
# "Draft Kings" (pregame) and "Draft Kings - Live Odds" (provider id 200,
# in-play). Only pre-game items are used for picks and ledger prices.
ESPN_CORE_ODDS_URL = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/"
    "events/{game_id}/competitions/{game_id}/odds"
)
ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_ODDS_TTL = 300.0
ESPN_ODDS_FAILURE_TTL = 60.0
ESPN_LIVE_PROVIDER_IDS = {"200"}
ESPN_HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; NBA-Analytics/1.0)"}


class OddsCollector:
    """Collects betting odds from ESPN's keyless core feed, with The Odds API as fallback."""

    # Class-level circuit breaker to protect across all instances
    _circuit_breaker_until: float = 0.0
    _circuit_breaker_reason: str = ""
    _circuit_breaker_logged: bool = False

    # Class-level shared cache to persist across Streamlit reruns and multiple instances
    _shared_cached_games: Optional[list] = None
    _shared_cache_time: float = 0.0

    # Shared cache for keyless ESPN core odds keyed by ESPN event/game id
    _shared_espn_odds: Dict[str, Dict[str, Any]] = {}
    _shared_espn_scoreboard_events: Optional[list] = None
    _shared_espn_scoreboard_time: float = 0.0
    # Date-keyed scoreboard events for resolving a game id on another slate.
    _shared_espn_scoreboard_by_date: Dict[str, Dict[str, Any]] = {}

    def __init__(self, max_retries: int = 3, retry_delay: float = 0.1, backoff_factor: float = 2.0):
        try:
            from config import ODDS_API_KEY
            self.api_key = ODDS_API_KEY
        except Exception:
            self.api_key = ""
        if not self.api_key:
            try:
                import streamlit as st
                self.api_key = st.secrets.get("ODDS_API_KEY", "")
            except Exception:
                pass
        self.base_url = 'https://api.the-odds-api.com/v4/sports/basketball_nba/odds'
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.backoff_factor = backoff_factor
        self._cached_games = None
        self._cache_time = 0
        self._logged_no_key = False
        self.time = time

    def clear_cache(self) -> None:
        """Clear memory cache for odds."""
        self._cached_games = None
        self._cache_time = 0
        self._logged_no_key = False
        OddsCollector._shared_cached_games = None
        OddsCollector._shared_cache_time = 0.0
        OddsCollector._shared_espn_odds = {}
        OddsCollector._shared_espn_scoreboard_events = None
        OddsCollector._shared_espn_scoreboard_time = 0.0
        OddsCollector._shared_espn_scoreboard_by_date = {}

    @classmethod
    def reset_circuit_breaker(cls) -> None:
        """Reset the class-level circuit breaker."""
        cls._circuit_breaker_until = 0.0
        cls._circuit_breaker_reason = ""
        cls._circuit_breaker_logged = False
        cls._shared_cached_games = None
        cls._shared_cache_time = 0.0
        cls._shared_espn_odds = {}
        cls._shared_espn_scoreboard_events = None
        cls._shared_espn_scoreboard_time = 0.0
        cls._shared_espn_scoreboard_by_date = {}

    def _resolve_raw_dir(self) -> str:
        """Resolve path to data/raw directory."""
        try:
            from config import RAW_DIR
            if os.path.isdir(RAW_DIR):
                return RAW_DIR
        except Exception:
            pass
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        raw_path = os.path.join(base, 'data', 'raw')
        if os.path.isdir(raw_path):
            return raw_path
        cwd_raw = os.path.join(os.getcwd(), 'data', 'raw')
        return cwd_raw

    def _load_fallback_csv(self, filename: str = 'espn_recent_games.csv') -> pd.DataFrame:
        """Load fallback CSV from data/raw/ directory."""
        raw_dir = self._resolve_raw_dir()
        path = os.path.join(raw_dir, filename)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                logger.info(
                    f"Live odds request failed/unavailable; activating fallback data from {path} ({len(df)} rows)"
                )
                return df
            except Exception as e:
                logger.error(f"Failed to read fallback CSV {path}: {e}")
        else:
            logger.warning(f"Fallback CSV {path} not found.")
        return pd.DataFrame()

    def _load_fallback_odds_list(self) -> list:
        """Construct fallback game odds list from cached espn_recent_games.csv."""
        df = self._load_fallback_csv('espn_recent_games.csv')
        if df.empty:
            return []

        games = []
        for _, row in df.iterrows():
            h_team = str(row.get('home_team', ''))
            a_team = str(row.get('away_team', ''))
            if not h_team or not a_team or h_team == 'nan' or a_team == 'nan':
                continue

            from config import calculate_home_spread
            spread_val = calculate_home_spread(row.get('spread'), h_team, a_team)
            if spread_val is None:
                spread_val = 0.0

            ou_val = 225.0
            raw_ou = row.get('over_under')
            if pd.notna(raw_ou):
                try:
                    ou_val = float(raw_ou)
                except (ValueError, TypeError):
                    ou_val = 225.0

            games.append({
                'id': str(row.get('game_id', '')),
                'home_team': h_team,
                'away_team': a_team,
                'bookmakers': [
                    {
                        'title': 'Consensus',
                        'markets': [
                            {
                                'key': 'spreads',
                                'outcomes': [
                                    {'name': h_team, 'point': spread_val, 'price': -110},
                                    {'name': a_team, 'point': -spread_val, 'price': -110}
                                ]
                            },
                            {
                                'key': 'totals',
                                'outcomes': [
                                    {'name': 'Over', 'point': ou_val, 'price': -110},
                                    {'name': 'Under', 'point': ou_val, 'price': -110}
                                ]
                            }
                        ]
                    }
                ]
            })
        return games

    def _fetch_all_odds(self) -> list:
        """Fetch all odds from API with retry backoff and fallback on failure."""
        now = self.time.time()
        # 1. Instance cache (for unit tests / custom overrides)
        if self._cached_games is not None and (now - self._cache_time) < 3600:
            return self._cached_games

        # 2. Class-level shared cache (persists across Streamlit reruns)
        if OddsCollector._shared_cached_games is not None and (now - OddsCollector._shared_cache_time) < 3600:
            self._cached_games = OddsCollector._shared_cached_games
            self._cache_time = OddsCollector._shared_cache_time
            return OddsCollector._shared_cached_games

        # Check class-level circuit breaker (e.g. quota exhausted or API key invalid)
        if now < OddsCollector._circuit_breaker_until:
            if not OddsCollector._circuit_breaker_logged:
                logger.info(
                    f"[OddsCollector] Circuit breaker active until {int(OddsCollector._circuit_breaker_until - now)}s "
                    f"({OddsCollector._circuit_breaker_reason}). Skipping live API requests and using fallback."
                )
                OddsCollector._circuit_breaker_logged = True
            self._cached_games = []
            self._cache_time = now
            return []

        if not self.api_key:
            try:
                from config import ODDS_API_KEY
                self.api_key = ODDS_API_KEY
            except Exception:
                pass
            if not self.api_key:
                try:
                    import streamlit as st
                    self.api_key = st.secrets.get("ODDS_API_KEY", "")
                except Exception:
                    pass

        if not self.api_key:
            if not self._logged_no_key:
                logger.info("ODDS_API_KEY not set; skipping live bookmakers fetch.")
                self._logged_no_key = True
            # Cache empty result for 1 hour so it does not spam logs on every game & 10s refresh
            self._cached_games = []
            self._cache_time = now
            OddsCollector._shared_cached_games = []
            OddsCollector._shared_cache_time = now
            return []

        params = {
            'apiKey': self.api_key,
            'regions': 'us',
            'markets': 'spreads,totals',
            'bookmakers': 'draftkings,fanduel,betmgm,caesars',
            'oddsFormat': 'american'
        }

        last_error = None
        for attempt in range(self.max_retries):
            try:
                res = requests.get(self.base_url, params=params, timeout=10)

                # Check for quota exhaustion (401 OUT_OF_USAGE_CREDITS) or access denied (401/403)
                if res.status_code in [401, 403] or "OUT_OF_USAGE_CREDITS" in res.text:
                    reason = "OUT_OF_USAGE_CREDITS" if "OUT_OF_USAGE_CREDITS" in res.text else f"Status {res.status_code}"
                    logger.warning(
                        f"[OddsCollector] The Odds API quota reached or unauthorized ({reason}): {res.text[:200]}. "
                        f"Activating 1-hour circuit breaker to prevent retry spam and latency. "
                        f"Falling back to ESPN/consensus odds."
                    )
                    OddsCollector._circuit_breaker_until = now + 3600.0
                    OddsCollector._circuit_breaker_reason = reason
                    OddsCollector._circuit_breaker_logged = True
                    self._cached_games = []
                    self._cache_time = now
                    OddsCollector._shared_cached_games = []
                    OddsCollector._shared_cache_time = now
                    return []

                if res.status_code in [429, 500, 502, 503, 504]:
                    raise requests.exceptions.HTTPError(
                        f"HTTP {res.status_code}: {res.text[:200]}",
                        response=res
                    )
                if res.status_code != 200:
                    raise requests.exceptions.RequestException(
                        f"Status {res.status_code}: {res.text[:200]}"
                    )

                self._cached_games = res.json()
                self._cache_time = now
                OddsCollector._shared_cached_games = self._cached_games
                OddsCollector._shared_cache_time = now
                OddsCollector._circuit_breaker_until = 0.0
                OddsCollector._circuit_breaker_logged = False
                return self._cached_games

            except Exception as e:
                last_error = e
                logger.warning(
                    f"Attempt {attempt + 1}/{self.max_retries} failed fetching odds: {e}"
                )
                if attempt < self.max_retries - 1:
                    sleep_time = self.retry_delay * (self.backoff_factor ** attempt)
                    self.time.sleep(sleep_time)

        logger.warning(
            f"All {self.max_retries} attempts failed to fetch live odds: {last_error}"
        )
        # Cache failure for 300s (5 minutes) so remaining games in slate don't repeat retries
        self._cached_games = []
        self._cache_time = now
        OddsCollector._shared_cached_games = []
        OddsCollector._shared_cache_time = now
        return []

    @staticmethod
    def _to_float(value: Any) -> Optional[float]:
        """Coerce a numeric-ish value to float; return None for blanks/NaN."""
        if value is None:
            return None
        try:
            num = float(value)
        except (TypeError, ValueError):
            return None
        if num != num:  # NaN
            return None
        return num

    def _http_get_json(self, url: str, timeout: float = 10.0) -> Any:
        """Best-effort JSON GET used by the keyless ESPN feed."""
        try:
            res = requests.get(url, headers=ESPN_HTTP_HEADERS, timeout=timeout)
            if res.status_code != 200:
                logger.warning(f"[OddsCollector] ESPN odds HTTP {res.status_code} for {url}")
                return None
            return res.json()
        except Exception as exc:
            logger.warning(f"[OddsCollector] ESPN odds request failed for {url}: {exc}")
            return None

    def _parse_espn_odds_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Convert one ESPN core odds provider item into the legacy odds schema."""
        parsed: Dict[str, Any] = {
            'spreads': {},
            'totals': {},
            'source': 'espn',
            'provider': None,
        }
        if not isinstance(item, dict):
            return parsed

        provider_name = str((item.get('provider') or {}).get('name') or 'Draft Kings').strip()
        parsed['provider'] = f"ESPN:{provider_name}"

        spread = self._to_float(item.get('spread'))
        over_under = self._to_float(item.get('overUnder'))
        home_odds = item.get('homeTeamOdds') or {}
        away_odds = item.get('awayTeamOdds') or {}
        home_price = self._to_float(home_odds.get('spreadOdds'))
        away_price = self._to_float(away_odds.get('spreadOdds'))
        over_price = self._to_float(item.get('overOdds'))
        under_price = self._to_float(item.get('underOdds'))

        if spread is not None:
            parsed['spreads'][provider_name] = {
                'home': spread,
                'away': -spread,
                'home_price': home_price,
                'away_price': away_price,
            }
        if over_under is not None:
            parsed['totals'][provider_name] = {
                'over': over_under,
                'under': over_under,
                'over_price': over_price,
                'under_price': under_price,
            }
        return parsed

    def _fetch_espn_game_odds(self, game_id: str) -> Optional[Dict[str, Any]]:
        """Fetch keyless ESPN core odds for one event, ignoring in-play items."""
        gid = str(game_id or '').strip()
        if not gid:
            return None
        now = self.time.time()
        cached = OddsCollector._shared_espn_odds.get(gid)
        if cached and (now - cached.get('ts', 0.0)) < cached.get('ttl', ESPN_ODDS_TTL):
            return cached.get('data')

        url = ESPN_CORE_ODDS_URL.format(game_id=gid)
        listing = self._http_get_json(url)
        items = listing.get('items', []) if isinstance(listing, dict) else []

        chosen: Optional[Dict[str, Any]] = None
        for entry in items:
            if not isinstance(entry, dict):
                continue
            if 'spread' in entry or 'overUnder' in entry:
                payload = entry
            else:
                ref = str(entry.get('$ref') or '')
                if not ref:
                    continue
                # Provider id 200 is DraftKings live/in-play odds; never use it.
                if '/odds/200' in ref:
                    continue
                payload = self._http_get_json(ref)
                if not isinstance(payload, dict):
                    continue

            provider = payload.get('provider') or {}
            provider_id = str(provider.get('id') or '')
            provider_name = str(provider.get('name') or '')
            if provider_id in ESPN_LIVE_PROVIDER_IDS or 'live' in provider_name.lower():
                continue
            parsed = self._parse_espn_odds_item(payload)
            if parsed['spreads'] or parsed['totals']:
                chosen = parsed
                break

        if chosen is None:
            OddsCollector._shared_espn_odds[gid] = {
                'ts': now, 'ttl': ESPN_ODDS_FAILURE_TTL, 'data': None,
            }
            return None
        OddsCollector._shared_espn_odds[gid] = {
            'ts': now, 'ttl': ESPN_ODDS_TTL, 'data': chosen,
        }
        return chosen

    @staticmethod
    def _normalize_scoreboard_date(game_date: Any) -> Optional[str]:
        """Convert a slate date to ESPN's YYYYMMDD query key, or None."""
        if game_date is None:
            return None
        if hasattr(game_date, 'strftime'):
            try:
                return game_date.strftime('%Y%m%d')
            except Exception:
                pass
        raw = str(game_date).strip()
        if not raw or raw.lower() in {'none', 'nan'}:
            return None
        digits = raw.replace('-', '').replace('/', '')
        if len(digits) >= 8 and digits[:8].isdigit():
            return digits[:8]
        return None

    def _get_espn_scoreboard_events(self, game_date: Any = None) -> List[Dict[str, Any]]:
        """Return ESPN scoreboard events for today or a specific slate date."""
        now = self.time.time()
        date_key = self._normalize_scoreboard_date(game_date)
        if date_key:
            cached = OddsCollector._shared_espn_scoreboard_by_date.get(date_key)
            if cached is not None and (now - cached.get('ts', 0.0)) < ESPN_ODDS_TTL:
                return cached.get('events') or []
            board = self._http_get_json(f"{ESPN_SCOREBOARD_URL}?dates={date_key}")
            events = board.get('events', []) if isinstance(board, dict) else []
            OddsCollector._shared_espn_scoreboard_by_date[date_key] = {
                'ts': now, 'events': events,
            }
            return events

        if (
            OddsCollector._shared_espn_scoreboard_events is None
            or (now - OddsCollector._shared_espn_scoreboard_time) >= ESPN_ODDS_TTL
        ):
            board = self._http_get_json(ESPN_SCOREBOARD_URL)
            events = board.get('events', []) if isinstance(board, dict) else []
            OddsCollector._shared_espn_scoreboard_events = events
            OddsCollector._shared_espn_scoreboard_time = now
        return OddsCollector._shared_espn_scoreboard_events or []

    def _find_espn_game_id(self, home_team: str, away_team: str,
                           game_date: Any = None) -> Optional[str]:
        """Resolve an ESPN event id by team names on today's or a given slate."""
        events = self._get_espn_scoreboard_events(game_date)

        try:
            from config import normalize_team_name
        except Exception:
            def normalize_team_name(name):
                return name or ''

        target_home = normalize_team_name(home_team) or home_team
        target_away = normalize_team_name(away_team) or away_team
        for event in events:
            comps = event.get('competitions') or []
            comp = comps[0] if comps else {}
            home_name = away_name = None
            for competitor in comp.get('competitors', []) or []:
                team_name = (competitor.get('team') or {}).get('displayName')
                if competitor.get('homeAway') == 'home':
                    home_name = team_name
                elif competitor.get('homeAway') == 'away':
                    away_name = team_name
            if not home_name or not away_name:
                continue
            if (
                (normalize_team_name(home_name) or home_name) == target_home
                and (normalize_team_name(away_name) or away_name) == target_away
            ):
                return str(event.get('id') or '') or None
        return None

    def get_game_odds(self, home_team: str, away_team: str,
                      game_id: Optional[str] = None,
                      game_date: Any = None) -> Dict:
        """Fetch odds for a matchup; ESPN keyless feed first, The Odds API fallback."""
        try:
            gid = str(game_id).strip() if game_id is not None else ''
            # Only resolve by team names when The Odds API cache is not being
            # explicitly pinned by a caller/test. An explicit slate date is a
            # deliberate lookup even when that cache is non-empty.
            if not gid and (self._cached_games is None or game_date):
                gid = self._find_espn_game_id(
                    home_team, away_team, game_date=game_date
                ) or ''
            if gid:
                espn_odds = self._fetch_espn_game_odds(gid)
                if espn_odds and (espn_odds.get('spreads') or espn_odds.get('totals')):
                    return espn_odds
        except Exception as exc:
            logger.warning(f"Error getting ESPN odds: {exc}; falling back to The Odds API.")

        try:
            games = self._fetch_all_odds()
            if not games:
                return {
                    'spreads': {},
                    'totals': {}
                }

            from config import normalize_team_name, resolve_team_info

            def match_team(api_name, search_name):
                if not api_name or not search_name:
                    return False
                norm_api = normalize_team_name(api_name)
                norm_search = normalize_team_name(search_name)
                if norm_api and norm_search and norm_api == norm_search:
                    return True
                info_api = resolve_team_info(api_name)
                info_search = resolve_team_info(search_name)
                if info_api and info_search:
                    return info_api.get("abbreviation") == info_search.get("abbreviation")
                return str(api_name).strip().lower() == str(search_name).strip().lower()

            for game in games:
                if match_team(game.get('home_team', ''), home_team) and match_team(game.get('away_team', ''), away_team):
                    return self._parse_bookmakers(game.get('bookmakers', []), game.get('home_team', ''), game.get('away_team', ''))

            # If matchup not found in odds feed, return empty dict so callers know no odds were found
            return {
                'spreads': {},
                'totals': {}
            }
        except Exception as e:
            logger.warning(f"Error getting game odds: {e}; returning empty lines.")
            return {
                'spreads': {},
                'totals': {}
            }

    def _parse_bookmakers(self, bookmakers_data: list, home_team: str, away_team: str) -> Dict:
        """Parse raw bookmaker data into a clean dictionary of lines."""
        parsed = {
            'spreads': {},
            'totals': {}
        }

        for bookie in bookmakers_data:
            b_name = bookie.get('title', 'Unknown')

            for market in bookie.get('markets', []):
                if market.get('key') == 'spreads':
                    spread_data = {}
                    for outcome in market.get('outcomes', []):
                        if outcome.get('name') == home_team:
                            spread_data['home'] = outcome.get('point')
                            spread_data['home_price'] = outcome.get('price')
                        elif outcome.get('name') == away_team:
                            spread_data['away'] = outcome.get('point')
                            spread_data['away_price'] = outcome.get('price')
                    if spread_data:
                        parsed['spreads'][b_name] = spread_data

                elif market.get('key') == 'totals':
                    total_data = {}
                    for outcome in market.get('outcomes', []):
                        if outcome.get('name') == 'Over':
                            total_data['over'] = outcome.get('point')
                            total_data['over_price'] = outcome.get('price')
                        elif outcome.get('name') == 'Under':
                            total_data['under'] = outcome.get('point')
                            total_data['under_price'] = outcome.get('price')
                    if total_data:
                        parsed['totals'][b_name] = total_data

        return parsed

    def get_consensus_lines(self, parsed_odds: Dict) -> Tuple[Optional[float], Optional[float]]:
        """Calculate the most common (mode) line to use as baseline for analysis.
        Returns (home_spread, over_under_total)
        """
        if not parsed_odds or not isinstance(parsed_odds, dict):
            return None, None

        home_spreads = [d.get('home') for d in parsed_odds.get('spreads', {}).values() if d.get('home') is not None]
        totals = [d.get('over') for d in parsed_odds.get('totals', {}).values() if d.get('over') is not None]

        consensus_spread = None
        if home_spreads:
            consensus_spread = max(set(home_spreads), key=home_spreads.count)

        consensus_total = None
        if totals:
            consensus_total = max(set(totals), key=totals.count)

        return consensus_spread, consensus_total

    def get_best_line_shopping(self, parsed_odds: Dict, pick_type: str, pick_team: str = None) -> str:
        """Find the best bookmaker for a specific pick."""
        if not parsed_odds or not isinstance(parsed_odds, dict):
            return ""
        return ""

    def get_odds_dataframe(self) -> pd.DataFrame:
        """Return odds data as a DataFrame, falling back to local cache on error."""
        try:
            games = self._fetch_all_odds()
            records = []
            for g in games:
                h = g.get('home_team', '')
                a = g.get('away_team', '')
                parsed = self._parse_bookmakers(g.get('bookmakers', []), h, a)
                c_spread, c_total = self.get_consensus_lines(parsed)
                records.append({
                    'home_team': h,
                    'away_team': a,
                    'spread': c_spread,
                    'over_under': c_total
                })
            if records:
                return pd.DataFrame(records)
        except Exception as e:
            logger.warning(f"Error creating odds dataframe: {e}; activating fallback data.")

        # Fallback to games built from fallback list with matching schema
        fallback_games = self._load_fallback_odds_list()
        records = []
        for g in fallback_games:
            h = g.get('home_team', '')
            a = g.get('away_team', '')
            parsed = self._parse_bookmakers(g.get('bookmakers', []), h, a)
            c_spread, c_total = self.get_consensus_lines(parsed)
            records.append({
                'home_team': h,
                'away_team': a,
                'spread': c_spread,
                'over_under': c_total
            })
        if records:
            return pd.DataFrame(records)

        return pd.DataFrame(columns=['home_team', 'away_team', 'spread', 'over_under'])

    def get_odds_df(self) -> pd.DataFrame:
        """Alias for get_odds_dataframe."""
        return self.get_odds_dataframe()

    def get_odds_data(self) -> pd.DataFrame:
        """Alias for get_odds_dataframe."""
        return self.get_odds_dataframe()
