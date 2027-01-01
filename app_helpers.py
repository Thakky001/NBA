"""Pure UI helper functions extracted from ``app.py``.

Kept in a lightweight module so unit tests can import them without executing
the Streamlit script (whose startup builds the analyzer and refreshes caches).
"""

import html
import math
import os
import re
from typing import Any, Dict, Optional

import pandas as pd

from config import normalize_team_name
from processing.player_rating import ensure_eff_pg_column, normalize_name

POS_ORDER = {'PG': 1, 'SG': 2, 'G': 2.5, 'SF': 3, 'F': 3.5, 'PF': 4, 'C': 5}


def fetch_game_odds_compat(odds_coll, home_team, away_team, game_id=None):
    """Call with the ESPN game id, falling back for a stale collector class."""
    gid = str(game_id) if game_id else None
    try:
        return odds_coll.get_game_odds(home_team, away_team, game_id=gid)
    except TypeError:
        return odds_coll.get_game_odds(home_team, away_team)


def get_player_stats_and_injuries_map(as_of: str = "", data_dir: Optional[str] = None):
    """Load player season stats and the current injury map from cached CSVs."""
    stats_map = {}
    injuries_map = {}
    if data_dir is None:
        data_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'data'
        )

    # 1. Injuries from ESPN
    inj_path = os.path.join(data_dir, 'raw', 'espn_injuries.csv')
    if os.path.exists(inj_path):
        try:
            inj_df = pd.read_csv(inj_path)
            for _, r in inj_df.iterrows():
                p_name = r.get('player_name')
                if p_name and pd.notna(p_name):
                    norm = normalize_name(p_name)
                    st_val = str(r.get('status', '')).strip()
                    itype = str(r.get('type', '')).strip() if pd.notna(r.get('type')) else ''
                    injuries_map[norm] = {'status': st_val, 'type': itype}
        except Exception:
            pass

    # 2. Player season stats from NBA API
    p_path = os.path.join(data_dir, 'raw', 'nba_api_players.csv')
    if os.path.exists(p_path):
        try:
            p_df = ensure_eff_pg_column(pd.read_csv(p_path))
            for _, r in p_df.iterrows():
                p_name = r.get('PLAYER_NAME')
                if p_name and pd.notna(p_name):
                    norm = normalize_name(p_name)
                    gp = float(r.get('GP', 0))
                    pts = round(float(r.get('PTS', 0)) / max(gp, 1), 1) if gp > 0 else 0.0
                    reb = round(float(r.get('REB', 0)) / max(gp, 1), 1) if gp > 0 else 0.0
                    ast = round(float(r.get('AST', 0)) / max(gp, 1), 1) if gp > 0 else 0.0
                    eff_raw = r.get('EFF_PG', 0)
                    eff = round(float(eff_raw), 1) if pd.notna(eff_raw) else 0.0
                    stats_map[norm] = {'pts': pts, 'reb': reb, 'ast': ast, 'eff': eff}
        except Exception:
            pass

    return stats_map, injuries_map


def format_and_sort_starters(starters_list, pos_map, stats_map=None, injuries_map=None):
    if stats_map is None or injuries_map is None:
        try:
            s_map, i_map = get_player_stats_and_injuries_map()
            stats_map = stats_map or s_map
            injuries_map = injuries_map or i_map
        except Exception:
            stats_map = stats_map or {}
            injuries_map = injuries_map or {}

    formatted = []
    default_positions = ['PG', 'SG', 'SF', 'PF', 'C']
    for idx, s in enumerate(starters_list[:5]):
        name = s.get('name', '') if isinstance(s, dict) else str(s)
        pos = s.get('position', '').strip().upper() if isinstance(s, dict) else ''
        if not pos or pos not in POS_ORDER:
            clean_name = re.sub(r'[-_]', ' ', name.lower().strip())
            clean_name = re.sub(r'[^\w\s]', '', clean_name)
            clean_name = re.sub(r'\s+(?:jr|sr|ii|iii|iv|v)$', '', clean_name).strip()
            clean_name = re.sub(r'\s+', ' ', clean_name)
            raw_pos = pos_map.get(name.lower().strip()) or pos_map.get(clean_name, '')
            if 'POINT' in raw_pos or raw_pos == 'PG': pos = 'PG'
            elif 'SHOOTING' in raw_pos or raw_pos == 'SG': pos = 'SG'
            elif 'CENTER' in raw_pos or raw_pos == 'C': pos = 'C'
            elif 'POWER' in raw_pos or raw_pos == 'PF': pos = 'PF'
            elif 'SMALL' in raw_pos or raw_pos == 'SF': pos = 'SF'
            elif 'GUARD' in raw_pos or raw_pos == 'G': pos = 'PG' if idx == 0 else 'SG'
            elif 'FORWARD' in raw_pos or raw_pos == 'F': pos = 'SF' if idx <= 2 else 'PF'
            else:
                pos = default_positions[idx] if idx < len(default_positions) else 'G'

        norm = normalize_name(name)
        st_info = injuries_map.get(norm)
        st_stats = stats_map.get(norm)

        # Fallback to starters dict attributes if available
        s_dict_status = str(s.get('status', '')) if isinstance(s, dict) else ''
        s_dict_inj = str(s.get('injury_status', '')) if isinstance(s, dict) else ''

        # Determine status code, icon, class, and tooltip
        status_code = 'OK'
        status_icon = '🟢'
        status_class = 'status-ok'
        status_desc = 'พร้อมลงสนาม (Active)'

        if st_info:
            st_val = st_info['status'].lower()
            desc = f"{st_info['status']} ({st_info['type']})" if st_info['type'] else st_info['status']
            if 'out' in st_val:
                status_code, status_icon, status_class, status_desc = 'OUT', '🔴', 'status-out', desc
            elif any(k in st_val for k in ['day-to-day', 'gtd', 'questionable', 'doubtful']):
                status_code, status_icon, status_class, status_desc = 'GTD', '🟡', 'status-gtd', desc
        elif s_dict_inj:
            inj_lower = s_dict_inj.lower()
            if 'out' in inj_lower:
                status_code, status_icon, status_class, status_desc = 'OUT', '🔴', 'status-out', s_dict_inj
            elif any(k in inj_lower for k in ['gtd', 'qst', 'questionable', 'doubtful', 'day-to-day']):
                status_code, status_icon, status_class, status_desc = 'GTD', '🟡', 'status-gtd', s_dict_inj
        elif s_dict_status:
            stat_lower = s_dict_status.lower()
            if 'out' in stat_lower or 'unlikely' in stat_lower:
                status_code, status_icon, status_class, status_desc = 'OUT', '🔴', 'status-out', s_dict_status
            elif any(k in stat_lower for k in ['toss up', 'gtd', 'questionable', 'doubtful']):
                status_code, status_icon, status_class, status_desc = 'GTD', '🟡', 'status-gtd', s_dict_status
            else:
                status_code, status_icon, status_class, status_desc = 'OK', '🟢', 'status-ok', s_dict_status

        # Format stats chip (PTS, AST/REB, EFF)
        stat_chip = ''
        if st_stats:
            p_str = f"{st_stats['pts']:.1f}p"
            sec_str = f"{st_stats['ast']:.1f}a" if pos in ['PG', 'SG', 'G'] else f"{st_stats['reb']:.1f}r"
            eff_val = st_stats['eff']
            stat_chip = f"{p_str} {sec_str} | EFF {eff_val:.1f}"
        elif isinstance(s, dict) and s.get('eff_pg'):
            eff_val = float(s['eff_pg'])
            stat_chip = f"EFF {eff_val:.1f}"

        item = {
            'name': name,
            'position': pos,
            'status_code': status_code,
            'status_icon': status_icon,
            'status_class': status_class,
            'status_desc': status_desc,
            'stat_chip': stat_chip
        }
        formatted.append(item)

    formatted.sort(key=lambda x: POS_ORDER.get(x['position'], 9))
    return formatted


def _finite_nonnegative(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _standings_season_profile(team: str, standings_df: Optional[pd.DataFrame]) -> Optional[dict]:
    """Build a season profile row from ESPN standings totals, if usable."""
    if standings_df is None or standings_df.empty or 'team' not in standings_df.columns:
        return None

    norm_team = normalize_team_name(team) or str(team).strip()
    match = standings_df[
        standings_df['team'].apply(
            lambda name: (normalize_team_name(name) or str(name).strip()) == norm_team
            if pd.notna(name) else False
        )
    ]
    if match.empty:
        return None

    row = match.iloc[0]
    wins = _finite_nonnegative(row.get('wins'))
    losses = _finite_nonnegative(row.get('losses'))
    points_for = _finite_nonnegative(row.get('points_for'))
    points_against = _finite_nonnegative(row.get('points_against'))
    if None in (wins, losses, points_for, points_against):
        return None
    games_played = int(round(wins + losses))
    if games_played <= 0:
        return None

    return {
        'wins': int(round(wins)),
        'losses': int(round(losses)),
        'games_played': games_played,
        'avg_points_scored': round(points_for / games_played, 1),
        'avg_points_allowed': round(points_against / games_played, 1),
        'source': 'ESPN standings',
    }


def select_season_team_profile(
    team: str,
    game_logs_profile: Optional[dict],
    standings_df: Optional[pd.DataFrame],
) -> Optional[dict]:
    """Pick the fuller season profile: game logs unless ESPN has more games."""
    logs = None
    if game_logs_profile:
        try:
            games_played = int(game_logs_profile.get('games_played', 0))
        except (TypeError, ValueError):
            games_played = 0
        if games_played > 0:
            logs = {
                'wins': int(game_logs_profile['wins']),
                'losses': int(game_logs_profile['losses']),
                'games_played': games_played,
                'avg_points_scored': float(game_logs_profile['avg_points_scored']),
                'avg_points_allowed': float(game_logs_profile['avg_points_allowed']),
                'source': 'game logs',
            }

    standings = _standings_season_profile(team, standings_df)
    if standings is not None and (logs is None or standings['games_played'] > logs['games_played']):
        return standings
    if logs is not None:
        return logs
    return standings


def _season_profile_chips(profile: Optional[dict]) -> str:
    if not profile:
        return (
            '<span class="stat-chip record">ฤดูกาล —</span>'
            '<span class="stat-chip scoring">ทำได้ —</span>'
            '<span class="stat-chip allowed">เสีย —</span>'
        )
    record = f"{int(profile['wins'])}-{int(profile['losses'])}"
    return (
        f'<span class="stat-chip record">ฤดูกาล {record}</span>'
        f'<span class="stat-chip scoring">ทำได้ {float(profile["avg_points_scored"]):.1f}</span>'
        f'<span class="stat-chip allowed">เสีย {float(profile["avg_points_allowed"]):.1f}</span>'
    )


def _season_source_label(profile: Optional[dict]) -> str:
    if profile and profile.get('source'):
        return (
            '<div class="team-source-label">ที่มา: '
            f'{html.escape(str(profile["source"]))}</div>'
        )
    return '<div class="team-source-label muted">ที่มา: —</div>'


def select_derived_team_profile(
    team: str,
    derived_team_df: Optional[pd.DataFrame],
) -> Optional[dict]:
    """Build a display-only advanced-profile row from derived ESPN box stats."""
    if derived_team_df is None or derived_team_df.empty:
        return None
    if 'team' not in derived_team_df.columns:
        return None
    norm_team = normalize_team_name(team) or str(team).strip()
    match = derived_team_df[
        derived_team_df['team'].apply(
            lambda name: (normalize_team_name(name) or str(name).strip()) == norm_team
            if pd.notna(name) else False
        )
    ]
    if match.empty:
        return None
    row = match.iloc[0]

    def _num(key: str, positive: bool = False) -> Optional[float]:
        try:
            value = float(row.get(key))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        if positive and value <= 0:
            return None
        return value

    off_rating = _num('off_rating', positive=True)
    def_rating = _num('def_rating', positive=True)
    net_rating = _num('net_rating')
    pace = _num('pace', positive=True)
    if None in (off_rating, def_rating, net_rating, pace):
        return None
    games_played = int(round(_num('games_played') or 0))
    return {
        'off_rating': off_rating,
        'def_rating': def_rating,
        'net_rating': net_rating,
        'pace': pace,
        'games_played': games_played,
        'source': str(row.get('source') or 'ESPN box score (derived)'),
    }


def _derived_advanced_line(profile: Optional[dict]) -> str:
    if not profile:
        return ''
    source = html.escape(str(profile.get('source') or 'ESPN box score (derived)'))
    return (
        f'<div class="team-derived-stats" title="ที่มา: {source}">'
        f'<span>OFF {float(profile["off_rating"]):.1f}</span>'
        f'<span>DEF {float(profile["def_rating"]):.1f}</span>'
        f'<span>NET {float(profile["net_rating"]):+.1f}</span>'
        f'<span>PACE {float(profile["pace"]):.1f}</span>'
        f'<span class="derived-source-tag">ที่มา: {source}</span>'
        '</div>'
    )


def render_season_team_card(
    home_team: str,
    away_team: str,
    home_profile: Optional[dict],
    away_profile: Optional[dict],
    home_advanced: Optional[dict] = None,
    away_advanced: Optional[dict] = None,
) -> str:
    """Render the head-to-head full-season team summary card."""
    def _title(profile: Optional[dict]) -> str:
        if profile and profile.get('source'):
            return f' title="ที่มา: {html.escape(str(profile["source"]))}"'
        return ' title="ไม่พบข้อมูลสถิติฤดูกาล"'

    return f"""
    <div class="team-form-grid">
        <div class="team-form-card away"{_title(away_profile)}>
            <div class="team-form-header">
                <span class="team-role-tag">เยือน</span>
                <span class="team-name-label">{html.escape(str(away_team))}</span>
            </div>
            <div class="team-stat-badges">{_season_profile_chips(away_profile)}</div>
            {_season_source_label(away_profile)}
            {_derived_advanced_line(away_advanced)}
        </div>
        <div class="team-form-vs-badge">VS</div>
        <div class="team-form-card home"{_title(home_profile)}>
            <div class="team-form-header">
                <span class="team-name-label">{html.escape(str(home_team))}</span>
                <span class="team-role-tag home">เหย้า</span>
            </div>
            <div class="team-stat-badges">{_season_profile_chips(home_profile)}</div>
            {_season_source_label(home_profile)}
            {_derived_advanced_line(home_advanced)}
        </div>
    </div>
    """
