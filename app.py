import streamlit as st
import pandas as pd
from datetime import datetime, timezone, timedelta
import sys
import os
import re
import logging
import warnings
import time
import traceback

# Suppress framework deprecation warnings to keep logs clean
warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.getLogger("streamlit.deprecation_util").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)

# Page config - Executed immediately at the very top of script
st.set_page_config(
    page_title="StatEngine",
    layout="wide",
    page_icon="logo/favicon.png" if os.path.exists("logo/favicon.png") else "🏀",
    initial_sidebar_state="expanded"
)

# Streamlit Native App Logo for Sidebar and Navigation Header
if hasattr(st, 'logo') and os.path.exists("logo/logo.png"):
    try:
        st.logo("logo/logo.png", icon_image="logo/favicon.png")
    except Exception:
        pass

# Inject PWA metadata, Apple Touch Icon, and Mobile Web App title into parent DOM
import streamlit.components.v1 as components
components.html(
    """
    <script>
        (function() {
            try {
                const pDoc = window.parent.document;
                if (!pDoc) return;
                
                // 1. Force Page Title
                pDoc.title = "StatEngine";
                
                // 2. Set Apple Touch Icon
                let appleIcon = pDoc.querySelector("link[rel*='apple-touch-icon']");
                if (!appleIcon) {
                    appleIcon = pDoc.createElement('link');
                    appleIcon.rel = 'apple-touch-icon';
                    appleIcon.sizes = '180x180';
                    pDoc.head.appendChild(appleIcon);
                }
                appleIcon.href = "https://raw.githubusercontent.com/Thakky001/NBA/main/logo/apple-touch-icon.png";
                
                // 3. Set Favicon
                let favIcon = pDoc.querySelector("link[rel*='icon']");
                if (!favIcon) {
                    favIcon = pDoc.createElement('link');
                    favIcon.rel = 'icon';
                    pDoc.head.appendChild(favIcon);
                }
                favIcon.href = "https://raw.githubusercontent.com/Thakky001/NBA/main/logo/favicon.png";
                
                // 4. Set Mobile Web App Meta Titles
                let metaAppTitle = pDoc.querySelector("meta[name='apple-mobile-web-app-title']");
                if (!metaAppTitle) {
                    metaAppTitle = pDoc.createElement('meta');
                    metaAppTitle.name = 'apple-mobile-web-app-title';
                    pDoc.head.appendChild(metaAppTitle);
                }
                metaAppTitle.content = "StatEngine";
                
                let metaAppName = pDoc.querySelector("meta[name='application-name']");
                if (!metaAppName) {
                    metaAppName = pDoc.createElement('meta');
                    metaAppName.name = 'application-name';
                    pDoc.head.appendChild(metaAppName);
                }
                metaAppName.content = "StatEngine";
            } catch (e) {
                console.error("Failed to inject PWA meta:", e);
            }
        })();
    </script>
    """,
    height=0,
    width=0
)

THAI_TZ = timezone(timedelta(hours=7))

# Ensure current directory is at the beginning of sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from typing import Any, Dict, Optional
import importlib

def render_html(html_str: str):
    """Safely renders raw HTML in Streamlit without 4-space markdown codeblock wrapping."""
    cleaned = "\n".join(line.lstrip() for line in html_str.strip().splitlines())
    if hasattr(st, 'html'):
        st.html(cleaned)
    else:
        st.markdown(cleaned, unsafe_allow_html=True)

# NOTE: Do not evict analysis/processing modules from sys.modules here.
# Doing so left the parent packages cached with stale submodule attributes and
# made the re-import below raise ``KeyError: 'processing.feature_engineering'``
# on Python 3.14 after a Streamlit hot reload. A code push restarts the app, so
# explicit module eviction buys nothing and breaks the import.

from collectors.espn_collector import ESPNCollector
from collectors.odds_collector import OddsCollector
from processing.feature_engineering import FeatureEngineer
from analysis.trend_analyzer import TrendAnalyzer
from processing.player_rating import normalize_name

# Streamlit Cloud can keep an imported module alive across a code push. The
# previous OddsCollector.get_game_odds(home, away) had no ``game_id`` kwarg, so
# a stale module turns the slate's ESPN-id call into a TypeError on every game.
try:
    import inspect as _inspect
    import collectors.odds_collector as _odds_mod
    if 'game_id' not in _inspect.signature(
        _odds_mod.OddsCollector.get_game_odds
    ).parameters:
        _odds_mod = importlib.reload(_odds_mod)
        OddsCollector = _odds_mod.OddsCollector
        logger.warning("Reloaded stale collectors.odds_collector module")
except Exception as _reload_exc:
    logger.warning(f"Could not inspect/reload odds collector module: {_reload_exc}")

try:
    from analysis.betting_math import calculate_live_pace_projection, evaluate_live_pick
except (ImportError, KeyError, AttributeError):
    try:
        sys.modules.pop('analysis.betting_math', None)
        from analysis.betting_math import calculate_live_pace_projection, evaluate_live_pick
    except Exception:
        evaluate_live_pick = None
        def calculate_live_pace_projection(
            period: Any,
            clock_str: Any,
            home_score: Any,
            away_score: Any
        ) -> Optional[Dict[str, Any]]:
            """Fallback live pace projection engine."""
            try:
                if home_score is None or away_score is None:
                    return None
                h_pts = float(home_score)
                a_pts = float(away_score)
                total_pts = h_pts + a_pts
                if total_pts <= 0:
                    return None
                p_int = int(period) if period else 1
                raw_clock = str(clock_str).strip() if clock_str is not None else ""
                clock_lower = raw_clock.lower()
                phase = "IN_PLAY"
                status_label = f"Q{p_int} {raw_clock}" if p_int <= 4 else f"OT{p_int - 4} {raw_clock}"
                elapsed_total = 0.0

                if "half" in clock_lower or (p_int == 2 and raw_clock in ["0.0", "0:00", "0", ""]):
                    phase, status_label, elapsed_total = "HALFTIME", "ช่วงพักครึ่ง (Halftime)", 24.0
                elif "end of 1" in clock_lower or (p_int == 1 and raw_clock in ["0.0", "0:00", "0"]):
                    phase, status_label, elapsed_total = "QUARTER_BREAK", "จบควอเตอร์ 1 (End of Q1)", 12.0
                elif "end of 2" in clock_lower:
                    phase, status_label, elapsed_total = "HALFTIME", "ช่วงพักครึ่ง (Halftime)", 24.0
                elif "end of 3" in clock_lower or (p_int == 3 and raw_clock in ["0.0", "0:00", "0"]):
                    phase, status_label, elapsed_total = "QUARTER_BREAK", "จบควอเตอร์ 3 (End of Q3)", 36.0
                elif "end of 4" in clock_lower or (p_int == 4 and raw_clock in ["0.0", "0:00", "0"]):
                    phase, status_label, elapsed_total = "REGULATION_END", "จบควอเตอร์ 4 (End of Q4)", 48.0
                else:
                    if ":" in raw_clock:
                        mins, secs = map(float, raw_clock.split(":"))
                        rem = mins + secs / 60.0
                    else:
                        rem = float(raw_clock) / 60.0
                    p_len = 12.0 if p_int <= 4 else 5.0
                    elap = max(0.0, min(p_len, p_len - rem))
                    if p_int <= 4:
                        elapsed_total = (p_int - 1) * 12.0 + elap
                    else:
                        phase, elapsed_total = "OVERTIME", 48.0 + (p_int - 5) * 5.0 + elap

                if elapsed_total <= 0.5:
                    return None
                expected_total = 48.0 if p_int <= 4 else 48.0 + (p_int - 4) * 5.0
                pace = expected_total / elapsed_total
                proj_h = h_pts * pace
                proj_a = a_pts * pace
                return {
                    'elapsed_mins': round(elapsed_total, 1),
                    'target_mins': round(expected_total, 1),
                    'proj_total': round(proj_h + proj_a, 1),
                    'proj_margin': round(proj_h - proj_a, 1),
                    'proj_home': round(proj_h, 1),
                    'proj_away': round(proj_a, 1),
                    'scoring_rate': round(total_pts / elapsed_total, 2),
                    'phase': phase,
                    'status_label': status_label
                }
            except Exception:
                return None

# Resilient import for prediction_tracker with auto-reload
import importlib
try:
    import analysis.prediction_tracker
    importlib.reload(analysis.prediction_tracker)
    from analysis.prediction_tracker import (
        load_ledger,
        grade_finished_games,
        calculate_track_record,
        get_available_ledger_dates,
        ensure_published_columns,
        MODEL_VERSION,
    )
except Exception:
    try:
        from analysis.prediction_tracker import (
            load_ledger,
            grade_finished_games,
            calculate_track_record,
            get_available_ledger_dates,
            ensure_published_columns,
            MODEL_VERSION,
        )
    except Exception:
        def load_ledger(): return pd.DataFrame()
        def grade_finished_games(*a, **k): return 0
        def calculate_track_record(*a, **k): return {}
        def ensure_published_columns(df, *a, **k): return df
        MODEL_VERSION = 'nba-baseline-v4'
        def get_available_ledger_dates(*a, **k): return []

def safe_calculate_track_record(
    ledger_df: pd.DataFrame,
    published_only: bool = False,
    v3_only: bool = False,
    clash_filter: str = 'all'
) -> Dict[str, Any]:
    """Resilient wrapper for calculate_track_record that handles stale or mismatching function signatures."""
    try:
        res = calculate_track_record(
            ledger_df,
            published_only=published_only,
            v3_only=v3_only,
            clash_filter=clash_filter
        )
    except TypeError:
        try:
            res = calculate_track_record(
                ledger_df,
                published_only=published_only,
                v3_only=v3_only
            )
        except TypeError:
            try:
                res = calculate_track_record(ledger_df)
            except Exception:
                res = {}
        except Exception:
            res = {}
    except Exception:
        res = {}

    base_kpi = {'bets': 0, 'wins': 0, 'losses': 0, 'pushes': 0, 'win_rate': 0.0, 'net_units': 0.0, 'roi_pct': 0.0}
    if not isinstance(res, dict):
        res = {}
    for key in (
        'overall', 'strong', 'lean', 'over_under', 'spread',
        'strong_spread', 'strong_ou', 'lean_spread', 'lean_ou', 'verdict'
    ):
        if key not in res or not isinstance(res[key], dict):
            res[key] = dict(base_kpi)
        else:
            for sub_k, sub_def in base_kpi.items():
                if sub_k not in res[key]:
                    res[key][sub_k] = sub_def
    return res
from config import parse_spread, calculate_home_spread, resolve_team_info, normalize_team_name, t_rec, DATA_DIR, RAW_DIR
from analysis.publication import resolve_analysis

def t_dir(direction, factor_type):
    if factor_type == 'ou':
        if direction == 'over':
            return "📈"
        elif direction == 'under':
            return "📉"
        else:
            return "➖"
    else:
        return "🏠" if direction == 'home' else "✈️" if direction == 'away' else "➖" 



# Mobile PWA / Apple Touch Icon & Meta Injection
import base64
_apple_icon_b64 = ""
_fav_icon_b64 = ""
if os.path.exists("logo/apple-touch-icon.png"):
    with open("logo/apple-touch-icon.png", "rb") as _f:
        _apple_icon_b64 = base64.b64encode(_f.read()).decode("utf-8")
if os.path.exists("logo/favicon.png"):
    with open("logo/favicon.png", "rb") as _f:
        _fav_icon_b64 = base64.b64encode(_f.read()).decode("utf-8")

st.markdown(f"""
    <!-- Mobile PWA & Apple Touch Icons -->
    <link rel="apple-touch-icon" sizes="180x180" href="data:image/png;base64,{_apple_icon_b64}">
    <link rel="icon" type="image/png" sizes="128x128" href="data:image/png;base64,{_fav_icon_b64}">
    <meta name="apple-mobile-web-app-title" content="StatEngine">
    <meta name="application-name" content="StatEngine">
    <meta name="theme-color" content="#0B0F17">
    <script>
        (function() {{
            const title = "StatEngine";
            const appleIcon = "data:image/png;base64,{_apple_icon_b64}";
            const favIcon = "data:image/png;base64,{_fav_icon_b64}";

            function applyMobileMeta(doc) {{
                try {{
                    if (!doc) return;
                    doc.title = title;
                    
                    let appleLink = doc.querySelector("link[rel='apple-touch-icon']");
                    if (!appleLink) {{
                        appleLink = doc.createElement("link");
                        appleLink.rel = "apple-touch-icon";
                        doc.head.appendChild(appleLink);
                    }}
                    appleLink.href = appleIcon;
                    
                    let iconLink = doc.querySelector("link[rel*='icon']");
                    if (!iconLink) {{
                        iconLink = doc.createElement("link");
                        iconLink.rel = "shortcut icon";
                        doc.head.appendChild(iconLink);
                    }}
                    iconLink.href = favIcon;
                    
                    let metaTitle = doc.querySelector("meta[name='apple-mobile-web-app-title']");
                    if (!metaTitle) {{
                        metaTitle = doc.createElement("meta");
                        metaTitle.name = "apple-mobile-web-app-title";
                        doc.head.appendChild(metaTitle);
                    }}
                    metaTitle.content = title;
                }} catch (e) {{}}
            }}

            applyMobileMeta(document);
            try {{
                if (window.parent && window.parent.document) {{
                    applyMobileMeta(window.parent.document);
                }}
            }} catch (e) {{}}
        }})();
    </script>
""", unsafe_allow_html=True)

# Design System & Responsive Architecture (frontend-design + better-layout)
st.markdown("""
    <style>
    /* 1. Global Reset, Clean UI & Streamlit Chrome Removal */
    /* Hide ONLY right-side toolbar actions (Share, Star, GitHub, Edit), Deploy, 3-Dots Menu, and Decoration */
    #MainMenu,
    [data-testid="stMainMenu"],
    [data-testid="stToolbarActions"],
    .stToolbarActions,
    .stAppDeployButton,
    [data-testid="stDecoration"],
    footer,
    [data-testid="stFooter"] {
        display: none !important;
        visibility: hidden !important;
        pointer-events: none !important;
    }

    /* Hide Streamlit Community Cloud Manage app / Viewer Badge */
    [data-testid="stStatusWidget"],
    [data-testid="stViewerBadge"],
    div[class*="viewerBadge"],
    div[class*="styles_viewerBadge"],
    .viewerBadge_container__1QSob,
    .viewerBadge_link__1S137,
    .viewerBadge_text__1JaDK,
    div[class*="manageApp"],
    button[data-testid="manage-app-button"] {
        display: none !important;
        visibility: hidden !important;
        pointer-events: none !important;
    }
    html, body {
        overflow-x: hidden;
        scroll-behavior: smooth;
        scroll-padding-top: 4rem;
    }
    
    /* Remove wasteful default Streamlit top margin */
    .main .block-container {
        padding-top: 1.25rem !important;
        padding-bottom: 6.5rem !important; /* Extra bottom clearance for mobile so Streamlit Manage App button never covers cards */
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
        max-width: 1200px !important;
    }

    /* 2. Quant Typography & Tokens (frontend-design) */
    :root {
        --quant-hero-height: 94px;
        --quant-font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
        --quant-bg: #0B0F17;
        --quant-card-bg: #111827;
        --quant-card-border: rgba(255, 255, 255, 0.08);
        --quant-card-hover: rgba(59, 130, 246, 0.35);
        --quant-accent-blue: #3B82F6;
        --quant-accent-green: #10B981;
        --quant-accent-cyan: #06B6D4;
        --quant-accent-amber: #F59E0B;
        --quant-accent-rose: #F43F5E;
    }

    /* Monospaced Tabular Numbers */
    code, pre, [data-testid="stMetricValue"], [data-testid="stMetricDelta"] {
        font-family: var(--quant-font-mono) !important;
        font-variant-numeric: tabular-nums !important;
        letter-spacing: -0.02em;
    }

    /* Keep header & toolbar transparent and non-blocking */
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    .stAppToolbar {
        background: transparent !important;
        pointer-events: none !important;
    }

    /* Ensure the Expand / Collapse Sidebar Toggle button (Desktop & Mobile) is ALWAYS visible and clickable */
    [data-testid="stExpandSidebarButton"],
    button[data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapseButton"],
    button[data-testid="stSidebarCollapseButton"],
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"],
    header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"],
    header[data-testid="stHeader"] [data-testid="collapsedControl"],
    header[data-testid="stHeader"] [data-testid="stSidebarCollapsedControl"] {
        pointer-events: auto !important;
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
        z-index: 999999 !important;
    }

    [data-testid="stExpandSidebarButton"] button,
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="collapsedControl"] button,
    [data-testid="stSidebarCollapsedControl"] button,
    header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"] button,
    header[data-testid="stHeader"] [data-testid="collapsedControl"] button {
        pointer-events: auto !important;
        display: inline-flex !important;
        visibility: visible !important;
        opacity: 1 !important;
    }

    /* Style sidebar toggle button as a high-contrast touchable icon */
    [data-testid="stExpandSidebarButton"],
    header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"] {
        background: rgba(17, 24, 39, 0.85) !important;
        border: 1px solid rgba(59, 130, 246, 0.4) !important;
        border-radius: 8px !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.5) !important;
        padding: 4px 6px !important;
        margin: 6px !important;
    }
    [data-testid="stExpandSidebarButton"] svg,
    [data-testid="stSidebarCollapseButton"] svg {
        fill: #3B82F6 !important;
        color: #3B82F6 !important;
    }

    /* 3. Bespoke Sticky Quant Hero Component (frontend-design) */
    div[data-testid="stElementContainer"]:has(.quant-hero),
    div[data-testid="element-container"]:has(.quant-hero) {
        position: sticky !important;
        top: 0 !important;
        z-index: 998 !important;
    }
    .quant-hero {
        position: sticky !important;
        top: 0 !important;
        z-index: 998 !important;
        background: rgba(11, 15, 23, 0.96) !important;
        backdrop-filter: blur(14px) !important;
        -webkit-backdrop-filter: blur(14px) !important;
        border: 1px solid var(--quant-card-border);
        border-bottom: none !important;
        border-radius: 14px 14px 0 0 !important;
        padding: 0.75rem 1.15rem;
        margin-bottom: 0 !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
        position: relative;
        overflow: hidden;
    }
    .quant-hero::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0; height: 2px;
        background: linear-gradient(90deg, #3B82F6, #10B981, #06B6D4);
    }
    .quant-hero-badge {
        display: inline-flex;
        align-items: center;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 9999px;
        padding: 2px 10px;
        font-size: 0.70rem;
        font-weight: 700;
        color: #34D399;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    .quant-pulse-dot {
        display: inline-block;
        width: 6px;
        height: 6px;
        background: #10B981;
        border-radius: 50%;
        margin-right: 6px;
        box-shadow: 0 0 8px #10B981;
    }
    .quant-hero-title {
        font-size: 1.35rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        line-height: 1.2;
        margin-bottom: 0.2rem;
    }
    .quant-hero-subtitle {
        font-size: 0.78rem;
        color: #94A3B8;
        line-height: 1.3;
    }

    /* 4. Matchday Status Bar */
    .matchday-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid var(--quant-card-border);
        border-radius: 10px;
        padding: 0.6rem 0.85rem;
        margin-bottom: 0.85rem;
    }
    .matchday-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #E2E8F0;
    }
    .matchday-sync {
        font-size: 0.76rem;
        font-weight: 600;
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.1);
        border: 1px solid rgba(56, 189, 248, 0.25);
        padding: 2px 8px;
        border-radius: 6px;
    }
    .matchday-sync.final {
        color: #94A3B8;
        background: rgba(148, 163, 184, 0.12);
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    .matchday-sync.live {
        color: #F87171;
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(239, 68, 68, 0.35);
        animation: pulse-glow 1.5s infinite;
    }
    .matchday-sync.history {
        color: #A78BFA;
        background: rgba(167, 139, 250, 0.12);
        border: 1px solid rgba(167, 139, 250, 0.25);
    }
    .matchday-sync.upcoming {
        color: #34D399;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.3);
    }

    /* 4.1 Match Meta Strip (Time & Venue) */
    .match-meta-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 8px 16px;
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid var(--quant-card-border);
        border-radius: 8px;
        padding: 6px 12px;
        font-size: 0.82rem;
        color: #94A3B8;
        margin-bottom: 0.75rem;
        align-items: center;
    }
    .match-meta-strip span.time-highlight {
        color: #38BDF8;
        font-family: var(--quant-font-mono);
        font-weight: 600;
    }

    /* 4.2 Sports Scoreboard Banner */
    .scoreboard-banner {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.75) 0%, rgba(15, 23, 42, 0.95) 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.35);
    }
    .scoreboard-status-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        padding-bottom: 0.4rem;
    }
    .scoreboard-badge {
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        padding: 2px 8px;
        border-radius: 4px;
        text-transform: uppercase;
    }
    .scoreboard-badge.final {
        background: rgba(148, 163, 184, 0.15);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.3);
    }
    .scoreboard-badge.live {
        background: rgba(239, 68, 68, 0.2);
        color: #F87171;
        border: 1px solid #EF4444;
        animation: pulse-glow 1.5s infinite;
    }
    .scoreboard-teams {
        display: flex;
        justify-content: space-around;
        align-items: center;
        gap: 12px;
        margin: 0.4rem 0;
    }
    .score-team-box {
        display: flex;
        flex-direction: column;
        align-items: center;
        flex: 1;
    }
    .score-team-name {
        font-size: 0.92rem;
        font-weight: 700;
        color: #E2E8F0;
        text-align: center;
    }
    .score-team-pts {
        font-size: 1.85rem;
        font-weight: 900;
        font-family: var(--quant-font-mono);
        color: #F8FAFC;
        line-height: 1.1;
    }
    .score-team-pts.winner {
        color: #34D399;
        text-shadow: 0 0 12px rgba(52, 211, 153, 0.35);
    }
    .score-vs-divider {
        font-size: 1.1rem;
        font-weight: 800;
        color: #475569;
    }
    .scoreboard-footer {
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        color: #94A3B8;
        padding-top: 0.4rem;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
    }
    .scoreboard-footer strong {
        color: #38BDF8;
        font-family: var(--quant-font-mono);
    }

    /* 4.3 Head-to-Head Team Form Grid (frontend-design + better-layout) */
    .team-form-grid {
        display: flex;
        align-items: center;
        gap: 8px;
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid var(--quant-card-border);
        border-radius: 10px;
        padding: 8px 10px;
        margin-bottom: 0.75rem;
    }
    .team-form-card {
        flex: 1;
        display: flex;
        flex-direction: column;
        gap: 4px;
        min-width: 0;
    }
    .team-form-card.home {
        text-align: right;
        align-items: flex-end;
    }
    .team-form-header {
        display: flex;
        align-items: center;
        gap: 6px;
        width: 100%;
    }
    .team-form-card.home .team-form-header {
        justify-content: flex-end;
    }
    .team-role-tag {
        font-size: 0.68rem;
        font-weight: 700;
        padding: 1px 6px;
        border-radius: 4px;
        background: rgba(148, 163, 184, 0.12);
        color: #94A3B8;
        white-space: nowrap;
        flex-shrink: 0;
    }
    .team-role-tag.home {
        background: rgba(59, 130, 246, 0.15);
        color: #60A5FA;
    }
    .team-name-label {
        font-size: 0.88rem;
        font-weight: 700;
        color: #F8FAFC;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* 4.6 Modern Quantitative Analysis Cards (Spread & Over/Under) - strictly scoped */
    div[data-testid="stHorizontalBlock"]:has(.analysis-card) {
        align-items: stretch !important;
    }
    div[data-testid="stHorizontalBlock"]:has(.analysis-card) > div[data-testid="stColumn"],
    div[data-testid="stHorizontalBlock"]:has(.analysis-card) > div[data-testid="column"],
    div[data-testid="stHorizontalBlock"]:has(.analysis-card) > div.stColumn {
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 0% !important;
        min-width: 0 !important;
    }
    div[data-testid="stHorizontalBlock"]:has(.analysis-card) > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"],
    div[data-testid="stHorizontalBlock"]:has(.analysis-card) > div[data-testid="column"] > div[data-testid="stVerticalBlock"],
    div[data-testid="stHorizontalBlock"]:has(.analysis-card) > div.stColumn > div[data-testid="stVerticalBlock"] {
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 auto !important;
        height: 100% !important;
        width: 100% !important;
    }
    div[data-testid="stElementContainer"]:has(.analysis-card),
    div.element-container:has(.analysis-card),
    div[data-testid="stHtml"]:has(.analysis-card),
    div.stHtml:has(.analysis-card) {
        width: 100% !important;
        max-width: 100% !important;
    }
    .analysis-card {
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid var(--quant-card-border);
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 0.75rem;
        display: flex;
        flex-direction: column;
        gap: 10px;
        height: 100% !important;
        flex: 1 1 auto !important;
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
    }
    .starting5-card {
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid var(--quant-card-border);
        border-radius: 12px;
        padding: 10px 12px;
        margin-bottom: 0.65rem;
        height: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 auto !important;
    }
    .analysis-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: nowrap !important;
        gap: 8px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        padding-bottom: 6px;
        min-height: 28px;
    }
    .analysis-title {
        font-size: 0.90rem;
        font-weight: 700;
        color: #F8FAFC;
        display: flex;
        align-items: center;
        gap: 6px;
        white-space: nowrap;
        min-width: 0;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .market-line-pill {
        font-family: var(--quant-font-mono);
        font-size: 0.74rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 6px;
        background: rgba(56, 189, 248, 0.12);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.25);
        white-space: nowrap;
        flex-shrink: 0;
        margin-left: auto;
    }
    .live-pace-banner {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.3);
        border-radius: 6px;
        padding: 4px 8px;
        font-size: 0.76rem;
        color: #FCA5A5;
    }
    
    /* Structured Matchup Subrows (Spread & O/U) - Responsive & Clean */
    .matchup-roles-card {
        display: flex;
        flex-direction: column;
        gap: 5px;
        background: rgba(0, 0, 0, 0.22);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        padding: 6px 10px;
    }
    .matchup-role-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        min-height: 24px;
        gap: 8px;
    }
    .matchup-role-row:not(:last-child) {
        border-bottom: 1px dashed rgba(255, 255, 255, 0.06);
        padding-bottom: 4px;
    }
    .matchup-team-side {
        display: flex;
        align-items: center;
        gap: 8px;
        min-width: 0;
        overflow: hidden;
    }
    .role-pill {
        font-size: 0.72rem;
        font-weight: 700;
        padding: 2px 7px;
        border-radius: 4px;
        white-space: nowrap;
        flex-shrink: 0;
        width: 80px;
        min-width: 80px;
        text-align: center;
        display: inline-flex;
        align-items: center;
        justify-content: center;
    }
    .role-pill.fav {
        background: rgba(239, 68, 68, 0.18);
        color: #FCA5A5;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }
    .role-pill.dog {
        background: rgba(16, 185, 129, 0.18);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .role-pill.neutral {
        background: rgba(148, 163, 184, 0.15);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.3);
    }
    .matchup-team-name {
        font-size: 0.84rem;
        font-weight: 700;
        color: #F1F5F9;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .matchup-sub-desc {
        font-size: 0.74rem;
        color: #94A3B8;
        white-space: nowrap;
    }
    .matchup-point-val {
        font-family: var(--quant-font-mono);
        font-size: 0.88rem;
        font-weight: 800;
        white-space: nowrap;
        flex-shrink: 0;
    }
    .matchup-point-val.fav { color: #FCA5A5; }
    .matchup-point-val.dog { color: #6EE7B7; }
    .matchup-point-val.open { color: #CBD5E1; }
    .matchup-point-val.current { color: #38BDF8; }
    .trend-chip {
        font-size: 0.70rem;
        font-weight: 700;
        padding: 1px 6px;
        border-radius: 4px;
        white-space: nowrap;
        flex-shrink: 0;
    }
    .trend-chip.up {
        background: rgba(239, 68, 68, 0.18);
        color: #FCA5A5;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    .trend-chip.down {
        background: rgba(16, 185, 129, 0.18);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .trend-chip.flat {
        background: rgba(148, 163, 184, 0.15);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    .hero-pick-box {
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.14), rgba(16, 185, 129, 0.08));
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-radius: 10px;
        padding: 10px 12px;
        display: flex;
        flex-direction: column;
        gap: 6px;
    }
    .hero-pick-box.clash {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.12), rgba(239, 68, 68, 0.08));
        border-color: rgba(245, 158, 11, 0.35);
    }
    .hero-pick-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px;
    }
    .hero-pick-text {
        font-size: 1.02rem;
        font-weight: 800;
        color: #F8FAFC;
    }
    .hero-pick-badges {
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .confidence-pill {
        font-size: 0.72rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 4px;
        white-space: nowrap;
    }
    .confidence-pill.high {
        background: rgba(16, 185, 129, 0.2);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .confidence-pill.medium {
        background: rgba(56, 189, 248, 0.2);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.4);
    }
    .confidence-pill.caution {
        background: rgba(245, 158, 11, 0.2);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .confidence-pill.neutral {
        background: rgba(148, 163, 184, 0.2);
        color: #94A3B8;
        border: 1px solid rgba(148, 163, 184, 0.4);
    }
    .edge-pill {
        font-family: var(--quant-font-mono);
        font-size: 0.74rem;
        font-weight: 700;
        padding: 2px 7px;
        border-radius: 4px;
        background: rgba(255, 255, 255, 0.06);
        color: #E2E8F0;
        border: 1px solid rgba(255, 255, 255, 0.1);
        white-space: nowrap;
    }
    .win-prob-wrapper {
        display: flex;
        flex-direction: column;
        gap: 4px;
        margin-top: 2px;
    }
    .win-prob-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.76rem;
        color: #94A3B8;
        font-weight: 600;
    }
    .win-prob-header strong {
        color: #38BDF8;
        font-family: var(--quant-font-mono);
    }
    .custom-prob-bar {
        height: 6px;
        background: rgba(255, 255, 255, 0.08);
        border-radius: 999px;
        overflow: hidden;
        position: relative;
    }
    .custom-prob-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #0284C7, #10B981);
        transition: width 0.4s ease;
    }
    .custom-prob-fill.clash {
        background: linear-gradient(90deg, #F59E0B, #EF4444);
    }
    .market-callout {
        border-radius: 8px;
        padding: 8px 10px;
        font-size: 0.78rem;
        display: flex;
        flex-direction: column;
        gap: 6px;
    }
    .market-callout.warning {
        background: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, 0.25);
        color: #FDE68A;
    }
    .market-callout.success {
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.25);
        color: #A7F3D0;
    }
    .market-callout.info {
        background: rgba(56, 189, 248, 0.08);
        border: 1px solid rgba(56, 189, 248, 0.25);
        color: #BAE6FD;
    }
    .market-compare-grid {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 3px;
    }
    .market-compare-col {
        flex: 1 1 135px;
        background: rgba(0, 0, 0, 0.25);
        padding: 5px 8px;
        border-radius: 5px;
        font-size: 0.74rem;
    }
    .verdict-banner {
        display: block;
        font-size: 0.82rem;
        line-height: 1.5;
        padding: 6px 10px;
        border-radius: 6px;
        margin-top: 4px;
        word-break: break-word;
        overflow-wrap: break-word;
    }
    .verdict-banner.pass {
        background: rgba(239, 68, 68, 0.15);
        color: #FCA5A5;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }
    .verdict-banner.confirm {
        background: rgba(16, 185, 129, 0.15);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .verdict-badge {
        font-weight: 800;
        white-space: nowrap;
        display: inline-block;
        margin-right: 4px;
    }
    .verdict-title {
        font-weight: 700;
        display: inline;
    }
    .verdict-sep {
        color: rgba(255, 255, 255, 0.45);
        margin: 0 4px;
        display: inline;
    }
    .verdict-detail {
        font-weight: 400;
        opacity: 0.95;
        display: inline;
    }
    .model-metrics-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(115px, 1fr));
        gap: 6px;
        background: rgba(255, 255, 255, 0.015);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 8px;
        padding: 6px 8px;
    }
    .model-metric-item {
        display: flex;
        flex-direction: column;
        gap: 2px;
    }
    .model-metric-label {
        font-size: 0.65rem;
        color: #94A3B8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .model-metric-val {
        font-family: var(--quant-font-mono);
        font-size: 0.84rem;
        font-weight: 700;
        color: #F1F5F9;
    }
    .model-metric-val.pos { color: #34D399; }
    .model-metric-sub {
        font-size: 0.64rem;
        color: #64748B;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Factors Drawer embedded inside analysis cards */
    .factors-drawer {
        margin-top: auto; /* Snaps cleanly to the bottom edge of the card */
        background: rgba(0, 0, 0, 0.25);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 8px;
        overflow: hidden;
        transition: background-color 0.2s ease, border-color 0.2s ease;
    }
    .factors-drawer[open] {
        background: rgba(0, 0, 0, 0.40);
        border-color: rgba(56, 189, 248, 0.25);
    }
    .factors-drawer summary {
        font-size: 0.76rem;
        font-weight: 700;
        color: #94A3B8;
        padding: 7px 10px;
        cursor: pointer;
        user-select: none;
        list-style: none;
        display: flex;
        align-items: center;
        gap: 6px;
        transition: color 0.15s ease;
    }
    .factors-drawer summary::-webkit-details-marker {
        display: none;
    }
    .factors-drawer summary:hover {
        color: #38BDF8;
    }
    .factors-drawer summary .drawer-arrow {
        display: inline-block;
        transition: transform 0.2s ease;
        font-size: 0.70rem;
        color: #38BDF8;
    }
    .factors-drawer[open] summary .drawer-arrow {
        transform: rotate(90deg);
    }
    .factors-count-pill {
        font-size: 0.68rem;
        font-weight: 600;
        font-family: var(--quant-font-mono);
        padding: 1px 6px;
        border-radius: 4px;
        background: rgba(255, 255, 255, 0.06);
        color: #94A3B8;
        margin-left: auto;
    }
    .factors-drawer-content {
        padding: 6px 8px 8px 8px;
        border-top: 1px solid rgba(255, 255, 255, 0.06);
        display: flex;
        flex-direction: column;
        gap: 5px;
    }
    .factor-item {
        display: flex;
        flex-direction: column;
        gap: 3px;
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 6px;
        padding: 6px 8px;
        transition: background-color 0.15s ease;
    }
    .factor-item:hover {
        background: rgba(255, 255, 255, 0.045);
    }
    .factor-header {
        display: flex;
        align-items: center;
        gap: 7px;
    }
    .factor-icon-badge {
        font-size: 0.72rem;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 22px;
        height: 22px;
        border-radius: 5px;
        flex-shrink: 0;
        background: rgba(255, 255, 255, 0.05);
    }
    .factor-icon-badge.dir-home {
        background: rgba(245, 158, 11, 0.15);
        border: 1px solid rgba(245, 158, 11, 0.28);
    }
    .factor-icon-badge.dir-away {
        background: rgba(6, 182, 212, 0.15);
        border: 1px solid rgba(6, 182, 212, 0.28);
    }
    .factor-icon-badge.dir-over {
        background: rgba(244, 63, 94, 0.15);
        border: 1px solid rgba(244, 63, 94, 0.28);
    }
    .factor-icon-badge.dir-under {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.28);
    }
    .factor-icon-badge.dir-neutral {
        background: rgba(148, 163, 184, 0.12);
        border: 1px solid rgba(148, 163, 184, 0.22);
    }
    .factor-name {
        font-size: 0.80rem;
        font-weight: 700;
        color: #F1F5F9;
        line-height: 1.3;
    }
    .factor-val {
        font-size: 0.73rem;
        color: #CBD5E1;
        line-height: 1.45;
        padding-left: 29px;
        word-break: break-word;
        font-family: var(--quant-font-mono);
    }

    .team-stat-badges {
        display: flex;
        gap: 6px;
        flex-wrap: wrap;
    }
    .team-form-card.home .team-stat-badges {
        justify-content: flex-end;
    }
    .stat-chip {
        font-size: 0.76rem;
        font-family: var(--quant-font-mono);
        font-weight: 600;
        padding: 2px 7px;
        border-radius: 5px;
        white-space: nowrap;
        display: inline-flex;
        align-items: center;
    }
    .stat-chip.record {
        background: rgba(255, 255, 255, 0.06);
        color: #F1F5F9;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .stat-chip.scoring {
        background: rgba(56, 189, 248, 0.1);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.2);
    }
    .team-form-vs-badge {
        font-size: 0.7rem;
        font-weight: 800;
        color: #64748B;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        width: 24px;
        height: 24px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 50%;
        flex-shrink: 0;
    }

    /* 4.4 Injury & Lineup Modern Card */
    .injury-card {
        background: rgba(245, 158, 11, 0.04);
        border: 1px solid rgba(245, 158, 11, 0.2);
        border-radius: 8px;
        padding: 8px 12px;
        margin-bottom: 0.75rem;
        font-size: 0.82rem;
    }
    .injury-card-title {
        font-weight: 700;
        color: #FBBF24;
        margin-bottom: 4px;
        display: flex;
        align-items: center;
        gap: 4px;
    }
    .inj-player-chip {
        display: inline-flex;
        align-items: center;
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.25);
        border-radius: 4px;
        padding: 1px 6px;
        margin: 2px 4px 2px 0;
        font-size: 0.78rem;
        color: #FCA5A5;
    }

    /* 4.5 Starting 5 Lineup Board */
    .starting5-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.84rem;
        font-weight: 700;
        color: #E2E8F0;
        margin-bottom: 6px;
        padding-bottom: 4px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
    .starting5-list {
        display: flex;
        flex-direction: column;
        gap: 4px;
    }
    .starter-row {
        display: flex;
        align-items: center;
        gap: 8px;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 6px;
        padding: 4px 8px;
        transition: background 0.15s ease;
    }
    .starter-row:hover {
        background: rgba(255, 255, 255, 0.06);
    }
    .pos-badge {
        font-size: 0.72rem;
        font-weight: 800;
        font-family: var(--quant-font-mono);
        padding: 2px 0;
        border-radius: 4px;
        width: 32px;
        min-width: 32px;
        text-align: center;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .pos-badge.pos-pg { background: rgba(2, 132, 199, 0.2); color: #38BDF8; border: 1px solid rgba(2, 132, 199, 0.4); }
    .pos-badge.pos-sg { background: rgba(14, 165, 233, 0.2); color: #7DD3FC; border: 1px solid rgba(14, 165, 233, 0.4); }
    .pos-badge.pos-sf { background: rgba(139, 92, 246, 0.2); color: #C4B5FD; border: 1px solid rgba(139, 92, 246, 0.4); }
    .pos-badge.pos-pf { background: rgba(245, 158, 11, 0.2); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.4); }
    .pos-badge.pos-c  { background: rgba(16, 185, 129, 0.2); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.4); }
    .pos-badge.pos-g  { background: rgba(56, 189, 248, 0.2); color: #BAE6FD; border: 1px solid rgba(56, 189, 248, 0.4); }
    .pos-badge.pos-f  { background: rgba(168, 85, 247, 0.2); color: #E9D5FF; border: 1px solid rgba(168, 85, 247, 0.4); }
    .starter-name {
        font-size: 0.86rem;
        font-weight: 600;
        color: #F1F5F9;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        flex: 1 1 auto;
        min-width: 0;
    }
    .starter-status-badge {
        font-size: 0.68rem;
        font-weight: 700;
        font-family: var(--quant-font-mono);
        padding: 2px 7px;
        border-radius: 4px;
        white-space: nowrap;
        display: inline-flex;
        align-items: center;
        gap: 3px;
        letter-spacing: 0.2px;
        flex-shrink: 0;
        margin-left: auto;
    }
    .starter-status-badge.status-ok {
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.32);
    }
    .starter-status-badge.status-gtd {
        background: rgba(245, 158, 11, 0.14);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .starter-status-badge.status-out {
        background: rgba(239, 68, 68, 0.14);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.32);
    }

    /* 5. Modern Pill Tabs - Sticky & Docked to Quant Hero (Streamlit 1.40+ & React-Aria) */
    div[data-testid="stTabs"],
    div[data-testid="stTabs"] > div,
    div.stTabs {
        overflow: visible !important;
    }
    div[data-testid="stTabs"] [role="tablist"],
    div[data-testid="stTabs"] div[class*="e1ac7blb3"],
    div.stTabs [role="tablist"],
    div[data-baseweb="tab-list"] {
        position: -webkit-sticky !important;
        position: sticky !important;
        top: calc(var(--quant-hero-height) - 1px) !important;
        z-index: 997 !important;
        display: flex !important;
        width: 100% !important;
        background: rgba(11, 15, 23, 0.96) !important;
        backdrop-filter: blur(14px) !important;
        -webkit-backdrop-filter: blur(14px) !important;
        border-radius: 0 0 12px 12px !important;
        padding: 5px 8px !important;
        border: 1px solid var(--quant-card-border) !important;
        border-top: 1px dashed rgba(255, 255, 255, 0.08) !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5) !important;
        gap: 6px !important;
        margin-top: 0 !important;
        margin-bottom: 1rem !important;
    }
    div[data-testid="stTabs"] [role="tab"],
    div[data-testid="stTab"],
    div[data-testid="stTabs"] div[class*="e1ac7blb4"],
    div.stTabs [role="tab"],
    div[data-baseweb="tab"] {
        flex: 1 1 50% !important;
        justify-content: center !important;
        text-align: center !important;
        padding: 8px 12px !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        font-size: 0.90rem !important;
        color: #94A3B8 !important;
        border: none !important;
        background: transparent !important;
        transition: all 0.2s ease !important;
        cursor: pointer !important;
    }
    div[data-testid="stTabs"] [role="tab"][aria-selected="true"],
    div[data-testid="stTab"][aria-selected="true"],
    div[data-testid="stTabs"] div[class*="e1ac7blb4"][aria-selected="true"],
    div.stTabs [role="tab"][aria-selected="true"],
    div[data-baseweb="tab"][aria-selected="true"] {
        background: rgba(37, 99, 235, 0.25) !important;
        border: 1px solid rgba(59, 130, 246, 0.5) !important;
        color: #60A5FA !important;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.25) !important;
    }

    /* 6. Matchup Card Elevation (details & summary) */
    div[data-testid="stExpander"], details {
        border-radius: 12px !important;
        border: 1px solid var(--quant-card-border) !important;
        background-color: var(--quant-card-bg) !important;
        margin-bottom: 0.75rem !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2) !important;
        overflow: hidden !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stExpander"]:hover, details:hover {
        border-color: var(--quant-card-hover) !important;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3) !important;
    }
    div[data-testid="stExpander"] summary, details summary {
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        padding: 0.75rem 1rem !important;
        background: rgba(255, 255, 255, 0.02) !important;
        color: #F8FAFC !important;
        cursor: pointer !important;
    }

    /* 7. Metric Containers */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.02) !important;
        border: 1px solid var(--quant-card-border) !important;
        border-radius: 10px !important;
        padding: 0.65rem 0.85rem !important;
    }

    /* 7.1 Daily Track Record Recap (Spread & Over/Under Breakdown) */
    .daily-recap-box {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.95), rgba(30, 41, 59, 0.85));
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 1.15rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        display: flex;
        flex-direction: column;
        gap: 12px;
    }
    .daily-recap-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.07);
        padding-bottom: 10px;
    }
    .daily-recap-title-area {
        display: flex;
        flex-direction: column;
        gap: 4px;
    }
    .daily-recap-title {
        font-size: 1.02rem;
        font-weight: 800;
        color: #F8FAFC;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .daily-recap-title strong {
        color: #38BDF8;
        letter-spacing: 0.02em;
    }
    .daily-recap-meta {
        display: flex;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
    }
    .daily-meta-chip {
        font-size: 0.72rem;
        font-weight: 600;
        color: #94A3B8;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 5px;
        padding: 2px 7px;
    }
    .daily-meta-chip.success {
        color: #6EE7B7;
        background: rgba(16, 185, 129, 0.12);
        border-color: rgba(16, 185, 129, 0.25);
    }
    .daily-meta-chip.pending {
        color: #FCD34D;
        background: rgba(245, 158, 11, 0.12);
        border-color: rgba(245, 158, 11, 0.25);
    }
    .daily-overall-chip {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 6px 12px;
        border-radius: 8px;
        font-family: var(--quant-font-mono);
        box-sizing: border-box !important;
        max-width: 100%;
        transition: background 0.15s ease;
    }
    .daily-overall-chip.pos {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.32);
        color: #6EE7B7;
    }
    .daily-overall-chip.neg {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.32);
        color: #FCA5A5;
    }
    .daily-overall-chip.neutral {
        background: rgba(148, 163, 184, 0.10);
        border: 1px solid rgba(148, 163, 184, 0.25);
        color: #CBD5E1;
    }
    .daily-overall-left {
        display: flex;
        align-items: center;
        gap: 6px;
        white-space: nowrap;
    }
    .daily-overall-label {
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        opacity: 0.85;
    }
    .daily-overall-val {
        font-size: 0.94rem;
        font-weight: 800;
        letter-spacing: 0.02em;
    }
    .daily-overall-right {
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 0.74rem;
        white-space: nowrap;
        opacity: 0.95;
    }
    .daily-overall-divider {
        opacity: 0.35;
        font-size: 0.70rem;
    }
    .daily-overall-metric {
        font-weight: 500;
    }
    .daily-overall-metric strong {
        font-weight: 800;
    }

    /* 2 Columns Cards Grid */
    .daily-recap-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
    }
    .daily-market-card {
        background: rgba(0, 0, 0, 0.3);
        border-radius: 10px;
        padding: 12px 14px;
        display: flex;
        flex-direction: column;
        gap: 10px;
    }
    .daily-market-card.spread {
        border: 1px solid rgba(56, 189, 248, 0.28);
        background: linear-gradient(145deg, rgba(56, 189, 248, 0.04), rgba(0, 0, 0, 0.35));
    }
    .daily-market-card.ou {
        border: 1px solid rgba(245, 158, 11, 0.28);
        background: linear-gradient(145deg, rgba(245, 158, 11, 0.04), rgba(0, 0, 0, 0.35));
    }
    .daily-market-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 6px;
    }
    .daily-market-title {
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 0.88rem;
        font-weight: 700;
        color: #F1F5F9;
    }
    .daily-market-badge {
        font-size: 0.65rem;
        font-weight: 800;
        font-family: var(--quant-font-mono);
        padding: 1px 6px;
        border-radius: 4px;
        letter-spacing: 0.04em;
        white-space: nowrap !important;
        flex-shrink: 0;
    }
    .daily-market-title span {
        white-space: nowrap !important;
    }
    .daily-market-badge.spread {
        background: rgba(56, 189, 248, 0.2);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.4);
    }
    .daily-market-badge.ou {
        background: rgba(245, 158, 11, 0.2);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .daily-wr-badge {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 2px 8px;
        border-radius: 5px;
        font-family: var(--quant-font-mono);
        font-weight: 800;
        font-size: 0.82rem;
        white-space: nowrap !important;
        flex-shrink: 0;
    }
    .daily-wr-badge.win {
        background: rgba(16, 185, 129, 0.2);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .daily-wr-badge.even {
        background: rgba(245, 158, 11, 0.2);
        color: #FCD34D;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .daily-wr-badge.loss {
        background: rgba(239, 68, 68, 0.2);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.4);
    }
    .daily-wr-badge.empty {
        background: rgba(148, 163, 184, 0.15);
        color: #94A3B8;
        border: 1px solid rgba(148, 163, 184, 0.3);
    }
    .daily-wr-label {
        font-size: 0.62rem;
        font-weight: 600;
        opacity: 0.8;
    }
    .daily-stat-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
    }
    .daily-stat-main {
        display: flex;
        flex-direction: column;
        gap: 2px;
    }
    .daily-wl-text {
        font-family: var(--quant-font-mono);
        font-size: 1.25rem;
        font-weight: 800;
        display: flex;
        align-items: baseline;
        gap: 4px;
    }
    .wl-w { color: #34D399; }
    .wl-l { color: #F87171; }
    .wl-p { color: #94A3B8; }
    .wl-div { color: rgba(255, 255, 255, 0.25); font-weight: 400; font-size: 1rem; }
    .daily-sub-text {
        font-size: 0.72rem;
        color: #94A3B8;
        font-weight: 500;
    }
    .daily-unit-block {
        display: flex;
        flex-direction: column;
        align-items: flex-end;
        gap: 2px;
        font-family: var(--quant-font-mono);
    }
    .daily-unit-val {
        font-size: 1.05rem;
        font-weight: 800;
    }
    .daily-unit-u {
        font-size: 0.72rem;
        font-weight: 500;
        opacity: 0.8;
    }
    .daily-roi-val {
        font-size: 0.74rem;
        font-weight: 700;
    }
    .daily-unit-block.pos .daily-unit-val,
    .daily-unit-block.pos .daily-roi-val {
        color: #34D399;
    }
    .daily-unit-block.neg .daily-unit-val,
    .daily-unit-block.neg .daily-roi-val {
        color: #F87171;
    }
    .daily-unit-block.neutral .daily-unit-val,
    .daily-unit-block.neutral .daily-roi-val {
        color: #94A3B8;
    }
    .daily-prog-bar {
        height: 6px;
        background: rgba(255, 255, 255, 0.08);
        border-radius: 999px;
        overflow: hidden;
        margin-top: 5px;
        display: flex;
        width: 100%;
    }
    .daily-prog-seg {
        height: 100%;
        transition: width 0.4s ease;
    }
    .daily-prog-seg.spread {
        background: linear-gradient(90deg, #0284C7, #10B981);
    }
    .daily-prog-seg.ou {
        background: linear-gradient(90deg, #F59E0B, #10B981);
    }
    .daily-prog-seg.loss {
        background: rgba(239, 68, 68, 0.75);
    }
    .daily-prog-seg.empty {
        background: rgba(148, 163, 184, 0.25);
    }

    /* ========================================================
       DESKTOP: Lock sidebar permanently open (min-width: 992px)
       ======================================================== */
    @media (min-width: 992px) {
        /* Hide all sidebar collapse buttons on desktop so user cannot close it */
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stSidebarHeader"] button,
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"],
        section[data-testid="stSidebar"] button[aria-label*="sidebar" i],
        section[data-testid="stSidebar"] button[aria-label*="close" i],
        section[data-testid="stSidebar"] button[aria-label*="collapse" i],
        [data-testid="collapsedControl"] {
            display: none !important;
            visibility: hidden !important;
            pointer-events: none !important;
        }

        /* Permanently lock sidebar open and fixed width on desktop */
        section[data-testid="stSidebar"] {
            display: block !important;
            visibility: visible !important;
            transform: none !important;
            margin-left: 0 !important;
            min-width: 310px !important;
            max-width: 320px !important;
            width: 315px !important;
        }
    }

    /* 8. Mobile-First Layout & Touch Ergonomics (better-layout) */
    @media (max-width: 768px) {
        /* In game card analysis, stack Spread and Over/Under into full-width cards on mobile */
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) {
            flex-direction: column !important;
            gap: 10px !important;
            width: 100% !important;
        }
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) > div[data-testid="stColumn"],
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) > div[data-testid="column"],
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) > div.stColumn {
            width: 100% !important;
            min-width: 100% !important;
            max-width: 100% !important;
            flex: 1 1 100% !important;
            padding-left: 0 !important;
            padding-right: 0 !important;
        }
        /* Starting 5 Lineup Board full width stacking on mobile */
        div[data-testid="stHorizontalBlock"]:has(.starting5-card) {
            flex-direction: column !important;
            gap: 8px !important;
            width: 100% !important;
        }
        div[data-testid="stHorizontalBlock"]:has(.starting5-card) > div[data-testid="stColumn"],
        div[data-testid="stHorizontalBlock"]:has(.starting5-card) > div[data-testid="column"],
        div[data-testid="stHorizontalBlock"]:has(.starting5-card) > div.stColumn {
            width: 100% !important;
            min-width: 100% !important;
            max-width: 100% !important;
            flex: 1 1 100% !important;
            padding-left: 0 !important;
            padding-right: 0 !important;
        }
        .starter-stat-chip {
            font-size: 0.65rem !important;
            padding: 1px 4px !important;
        }
        .starter-status-badge {
            font-size: 0.65rem !important;
            padding: 1px 4px !important;
        }
        .analysis-card {
            padding: 10px 10px !important;
            margin-bottom: 8px !important;
        }
        .analysis-title {
            font-size: 0.88rem !important;
        }
        .market-line-pill {
            font-size: 0.72rem !important;
            padding: 2px 6px !important;
        }
        .matchup-roles-card {
            padding: 5px 8px !important;
        }
        .matchup-team-name {
            font-size: 0.80rem !important;
        }
        .role-pill {
            font-size: 0.68rem !important;
            padding: 1px 5px !important;
        }
        .matchup-point-val {
            font-size: 0.84rem !important;
        }
        .hero-pick-text {
            font-size: 0.95rem !important;
        }
        .market-compare-col {
            font-size: 0.74rem !important;
            padding: 5px 8px !important;
        }
        .verdict-banner {
            font-size: 0.78rem !important;
            padding: 6px 8px !important;
        }
        :root {
            --quant-hero-height: 70px;
        }
        .quant-hero {
            padding: 0.45rem 0.85rem !important;
            border-radius: 10px 10px 0 0 !important;
        }
        .quant-hero-badge {
            font-size: 0.65rem !important;
            padding: 1px 6px !important;
            margin-bottom: 1px !important;
        }
        .quant-hero-title {
            font-size: 1.05rem !important;
            line-height: 1.15 !important;
            margin-bottom: 1px !important;
        }
        .quant-hero-subtitle {
            font-size: 0.68rem !important;
            line-height: 1.2 !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }
        div[data-testid="stTabs"] [role="tablist"],
        div[data-testid="stTabs"] div[class*="e1ac7blb3"],
        div.stTabs [role="tablist"],
        div[data-baseweb="tab-list"] {
            top: calc(var(--quant-hero-height) - 1px) !important;
            padding: 3px 6px !important;
            border-radius: 0 0 10px 10px !important;
            gap: 4px !important;
            margin-bottom: 0.75rem !important;
        }
        div[data-testid="stTabs"] [role="tab"],
        div[data-testid="stTab"],
        div.stTabs [role="tab"],
        div[data-baseweb="tab"] {
            font-size: 0.80rem !important;
            padding: 6px 8px !important;
        }

        /* Enforce Touch Target >= 44px on interactive controls */
        .stButton > button {
            min-height: 44px !important;
            padding: 0.6rem 1.1rem !important;
            font-size: 0.95rem !important;
            border-radius: 8px !important;
            width: 100% !important;
        }

        /* Daily recap mobile responsive adjustment (better-layout) */
        .daily-recap-box {
            padding: 10px 12px !important;
            margin-bottom: 0.75rem !important;
            gap: 10px !important;
            box-sizing: border-box !important;
            width: 100% !important;
            max-width: 100% !important;
        }
        .daily-recap-header {
            flex-direction: column !important;
            align-items: stretch !important;
            gap: 8px !important;
            padding-bottom: 8px !important;
            box-sizing: border-box !important;
            width: 100% !important;
        }
        .daily-overall-chip {
            box-sizing: border-box !important;
            width: 100% !important;
            max-width: 100% !important;
            display: flex !important;
            align-items: center !important;
            justify-content: space-between !important;
            flex-wrap: wrap !important;
            gap: 6px 10px !important;
            padding: 7px 12px !important;
            margin: 0 !important;
        }
        .daily-overall-left {
            gap: 6px !important;
        }
        .daily-overall-label {
            font-size: 0.74rem !important;
        }
        .daily-overall-val {
            font-size: 0.92rem !important;
        }
        .daily-overall-right {
            font-size: 0.74rem !important;
            gap: 5px !important;
            margin-left: auto !important;
        }
        .daily-recap-grid {
            grid-template-columns: 1fr !important;
            gap: 8px !important;
        }
        .daily-market-card {
            padding: 10px 12px !important;
            gap: 8px !important;
        }
        .daily-market-header {
            gap: 4px !important;
        }
        .daily-market-title {
            font-size: 0.84rem !important;
            gap: 5px !important;
            white-space: nowrap !important;
        }
        .daily-market-badge {
            font-size: 0.62rem !important;
            padding: 1px 5px !important;
            white-space: nowrap !important;
        }
        .daily-wr-badge {
            font-size: 0.78rem !important;
            padding: 2px 6px !important;
            white-space: nowrap !important;
        }
        .daily-wl-text {
            font-size: 1.12rem !important;
        }
        .daily-unit-val {
            font-size: 0.95rem !important;
        }
        .daily-sub-text {
            font-size: 0.70rem !important;
        }
        .daily-roi-val {
            font-size: 0.72rem !important;
        }

        /* Matchup Analysis Cards on mobile (stretch flush to container borders) */
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) {
            flex-direction: column !important;
            gap: 10px !important;
            width: 100% !important;
        }
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) > div[data-testid="stColumn"],
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) > div[data-testid="column"],
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) > div.stColumn {
            width: 100% !important;
            min-width: 100% !important;
            max-width: 100% !important;
            flex: 1 1 100% !important;
            padding-left: 0 !important;
            padding-right: 0 !important;
            margin-bottom: 0.35rem !important;
        }
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) div[data-testid="stVerticalBlock"],
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) div[data-testid="stElementContainer"],
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) div.element-container,
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) div[data-testid="stHtml"],
        div[data-testid="stHorizontalBlock"]:has(.analysis-card) div.stHtml {
            width: 100% !important;
            max-width: 100% !important;
            box-sizing: border-box !important;
        }
        .analysis-card {
            width: 100% !important;
            max-width: 100% !important;
            box-sizing: border-box !important;
            padding: 10px 12px !important;
            margin-bottom: 0.4rem !important;
            height: auto !important;
            min-height: auto !important;
            flex: none !important;
        }
        .factors-drawer {
            margin-top: 6px !important;
        }
        .factor-item {
            padding: 5px 7px !important;
        }
        .factor-name {
            font-size: 0.77rem !important;
        }
        .factor-val {
            font-size: 0.71rem !important;
            padding-left: 27px !important;
        }
        div[data-testid="stNotification"],
        div[data-testid="stAlert"] {
            padding: 6px 10px !important;
            border-radius: 8px !important;
            margin: 4px 0 !important;
            font-size: 0.80rem !important;
        }
        div[data-testid="stColumn"] div[data-testid="stExpander"] {
            margin-bottom: 0.4rem !important;
        }
        div[data-testid="stColumn"] div[data-testid="stExpander"] summary {
            font-size: 0.82rem !important;
            padding: 0.45rem 0.75rem !important;
        }
        /* Compact metric padding for mobile */
        div[data-testid="stMetric"] {
            padding: 0.45rem 0.6rem !important;
            margin-bottom: 0.5rem !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.78rem !important;
        }
    }
    </style>
""", unsafe_allow_html=True)

# Sleek Custom Hero (frontend-design) with StatEngine Logo
import base64
_logo_b64 = ""
if os.path.exists("logo/logo.png"):
    with open("logo/logo.png", "rb") as _f:
        _logo_b64 = base64.b64encode(_f.read()).decode("utf-8")

_hero_logo_tag = f'<img src="data:image/png;base64,{_logo_b64}" style="height: 44px; width: 44px; object-fit: contain; filter: drop-shadow(0 0 10px rgba(59, 130, 246, 0.6)); vertical-align: middle; margin-right: 12px;">' if _logo_b64 else '🏀 '

st.markdown(f"""
<div class="quant-hero">
    <div class="quant-hero-badge">
        <span class="quant-pulse-dot"></span>
        <span>QUANT SPORTS INTELLIGENCE • LIVE ENGINE</span>
    </div>
    <div class="quant-hero-title" style="display: flex; align-items: center;">
        {_hero_logo_tag}
        <span>StatEngine</span>
    </div>
    <div class="quant-hero-subtitle">ระบบวิเคราะห์สถิติขั้นสูง • Pace & Efficiency • FiveThirtyEight MOV-Elo • CatBoost Residuals</div>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def get_espn_collector():
    return ESPNCollector()

def get_odds_collector():
    """Return a fresh OddsCollector bound to the currently loaded class.

    Deliberately not ``st.cache_resource``: the instance only holds config
    (network caches are class-level), and caching it can resurrect an object
    from an old class after a code push until the app is manually rebooted.
    """
    return OddsCollector()

def fetch_game_odds_compat(odds_coll, home_team, away_team, game_id=None):
    """Call with the ESPN game id, falling back for a stale collector class."""
    gid = str(game_id) if game_id else None
    try:
        return odds_coll.get_game_odds(home_team, away_team, game_id=gid)
    except TypeError:
        return odds_coll.get_game_odds(home_team, away_team)

espn = get_espn_collector()
odds_coll = get_odds_collector()

@st.cache_data(ttl=3600)
def get_espn_position_map():
    pos_map = {}
    data_dir = globals().get('DATA_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    p_path = os.path.join(data_dir, 'raw', 'espn_rosters.csv')
    if os.path.exists(p_path):
        try:
            df = pd.read_csv(p_path)
            for _, r in df.iterrows():
                p_name = str(r.get('name', '')).strip().lower()
                pos = str(r.get('position', '')).strip().upper()
                if p_name and pos and pos != 'NAN':
                    pos_map[p_name] = pos
                    # Suffix-stripped alias
                    clean_p = re.sub(r'[-_]', ' ', p_name)
                    clean_p = re.sub(r'[^\w\s]', '', clean_p)
                    clean_p = re.sub(r'\s+(?:jr|sr|ii|iii|iv|v)$', '', clean_p).strip()
                    clean_p = re.sub(r'\s+', ' ', clean_p)
                    if clean_p:
                        pos_map[clean_p] = pos
        except Exception:
            pass
    return pos_map

@st.cache_data(ttl=300)
def get_player_stats_and_injuries_map(as_of: str = ""):
    """Player stats plus the current injury map.

    ``as_of`` is only a cache key: pass the injury snapshot timestamp so the
    per-player badges can never be newer than the report the lineup came from.
    """
    stats_map = {}
    injuries_map = {}
    data_dir = globals().get('DATA_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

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
            p_df = pd.read_csv(p_path)
            for _, r in p_df.iterrows():
                p_name = r.get('PLAYER_NAME')
                if p_name and pd.notna(p_name):
                    norm = normalize_name(p_name)
                    gp = float(r.get('GP', 0))
                    pts = round(float(r.get('PTS', 0)) / max(gp, 1), 1) if gp > 0 else 0.0
                    reb = round(float(r.get('REB', 0)) / max(gp, 1), 1) if gp > 0 else 0.0
                    ast = round(float(r.get('AST', 0)) / max(gp, 1), 1) if gp > 0 else 0.0
                    eff = round(float(r.get('EFF_PG', 0)), 1)
                    stats_map[norm] = {'pts': pts, 'reb': reb, 'ast': ast, 'eff': eff}
        except Exception:
            pass

    return stats_map, injuries_map


POS_ORDER = {'PG': 1, 'SG': 2, 'G': 2.5, 'SF': 3, 'F': 3.5, 'PF': 4, 'C': 5}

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


def _render_spread_analysis_card(home, away, sp_val, open_spread, sp_res, rec_text, c_edge, win_p, is_clash_sp, is_live=False, live_proj=None, lm_data=None, is_anomaly=False, anomaly_msg="", factors=None):
    lm_data = lm_data or {}
    
    # 1. Consensus line pill (Compact with team abbreviation)
    if sp_val is not None:
        try:
            s_val = float(sp_val)
            h_info = resolve_team_info(home)
            h_abbr = h_info.get('abbreviation', home) if h_info else home
            sp_line_pill = f"{h_abbr} {s_val:+.1f}" if s_val != 0.0 else "Pick'em (0.0)"
        except Exception:
            sp_line_pill = str(sp_val)
    else:
        sp_line_pill = "ยังไม่ออกราคา"

    # 2. Roles Bar (Favorite vs Underdog - 2-row clean structured matchup)
    roles_html = ""
    if sp_val is not None:
        try:
            s_val = float(sp_val)
            if s_val < 0:
                fav_team, fav_pts = home, f"{s_val:+.1f}"
                dog_team, dog_pts = away, f"+{abs(s_val):.1f}"
            elif s_val > 0:
                fav_team, fav_pts = away, f"{-s_val:+.1f}"
                dog_team, dog_pts = home, f"+{s_val:.1f}"
            else:
                fav_team, fav_pts = home, "0.0"
                dog_team, dog_pts = away, "0.0"

            roles_html = f'''<div class="matchup-roles-card"><div class="matchup-roles-header" style="font-size:0.75rem; color:#94A3B8; margin-bottom:6px; font-weight:600;">📌 เส้นปัจจุบัน (Current Market Line)</div><div class="matchup-role-row"><div class="matchup-team-side"><span class="role-pill fav">🏷️ บ่อนเปิดต่อ</span><span class="matchup-team-name">{fav_team}</span></div><span class="matchup-point-val fav">{fav_pts}</span></div><div class="matchup-role-row"><div class="matchup-team-side"><span class="role-pill dog">🏷️ บ่อนเปิดรอง</span><span class="matchup-team-name">{dog_team}</span></div><span class="matchup-point-val dog">{dog_pts}</span></div></div>'''
        except Exception:
            roles_html = f'''<div class="matchup-roles-card"><div class="matchup-roles-header" style="font-size:0.75rem; color:#94A3B8; margin-bottom:6px; font-weight:600;">📌 เส้นปัจจุบัน (Current Market Line)</div><div class="matchup-role-row"><div class="matchup-team-side"><span class="role-pill neutral">⚖️ เรตราคาบ่อน</span><span class="matchup-team-name">{sp_line_pill}</span></div></div></div>'''

    # 3. Live Pace Banner if in-play
    live_banner_html = ""
    if is_live and live_proj:
        margin = live_proj.get('proj_margin', 0.0)
        proj_leader = home if margin > 0 else away
        live_banner_html = f'''<div class="live-pace-banner"><span>⚡ <strong>Live Proj Margin:</strong> {proj_leader} +{abs(margin):.1f} PTS</span><span style="color:#94A3B8;">({away} {live_proj.get("proj_away",0):.0f} - {live_proj.get("proj_home",0):.0f} {home})</span></div>'''

    # 4. Market Flow & Line Movement Context (Policy B: clash is a warning)
    lm_sp = sp_res.get('line_movement') or {}
    sp_verdict = lm_sp.get('verdict')
    is_clash_sp = is_clash_sp or (sp_verdict in ['CAPITAL_PRESERVATION', 'PASS', 'MOVE_CONFLICT'])
    is_pass_verdict = (sp_res.get('recommendation') == 'NEUTRAL')

    # Hero Pick Box (pick stays visible; clash adds a caution badge, never hides it)
    is_strong = ('STRONG' in sp_res.get('recommendation', '') or 'มั่นใจมาก' in rec_text) and not is_pass_verdict
    is_lean = ('LEAN' in sp_res.get('recommendation', '') or 'น่าสนใจ' in rec_text) and not is_pass_verdict
    
    raw_clean_rec = rec_text.replace('(มั่นใจมาก)', '').replace('(น่าสนใจ)', '').replace('🔥', '').replace('🏠', '').replace('✈️', '').replace('🎯', '').strip()
    
    if is_pass_verdict:
        conf_badge = '<span class="confidence-pill neutral">⚖️ ไม่มีไม้ / NEUTRAL</span>'
        box_class = "hero-pick-box"
        fill_class = "custom-prob-fill"
        clean_rec = "ไม่มีไม้ (NEUTRAL)"
    elif is_strong:
        conf_badge = '<span class="confidence-pill caution">⚠️ ตลาดสวนทาง</span>' if is_clash_sp else '<span class="confidence-pill high">🔥 มั่นใจมาก</span>'
        box_class = "hero-pick-box clash" if is_clash_sp else "hero-pick-box"
        fill_class = "custom-prob-fill clash" if is_clash_sp else "custom-prob-fill"
        clean_rec = raw_clean_rec
    elif is_lean:
        conf_badge = '<span class="confidence-pill caution">⚠️ ตลาดสวนทาง</span>' if is_clash_sp else '<span class="confidence-pill medium">⚡ น่าสนใจ</span>'
        box_class = "hero-pick-box clash" if is_clash_sp else "hero-pick-box"
        fill_class = "custom-prob-fill clash" if is_clash_sp else "custom-prob-fill"
        clean_rec = raw_clean_rec
    else:
        conf_badge = '<span class="confidence-pill neutral">⚖️ รอดู / สูสี</span>'
        box_class = "hero-pick-box"
        fill_class = "custom-prob-fill"
        clean_rec = raw_clean_rec

    prob_pct = f"{win_p * 100:.1f}%"
    edge_chip = f'<span class="edge-pill">Cover Edge: {c_edge:+.1f} แต้ม</span>' if c_edge else ''

    # 5. Market Flow & Line Movement Callout
    market_html = ""
    if lm_sp and lm_sp.get('badge'):
        badge_txt = lm_sp.get('badge', '')
        detail_txt = lm_sp.get('detail', '')
        m_prob = lm_sp.get('market_flow_prob')
        m_dir = lm_sp.get('market_flow_direction', '')
        diff_val = lm_sp.get('diff', 0.0)
        v_title = lm_sp.get('verdict_title', '')
        v_detail = lm_sp.get('verdict_detail', '')

        compare_html = ""
        if m_prob is not None and lm_sp.get('status') != 'NO_DATA':
            diff_str = f" ({diff_val:+.1f})" if abs(diff_val) >= 0.5 else ""
            compare_html = f'''<div class="market-compare-grid"><div class="market-compare-col"><span style="color:#94A3B8;">📊 ฝั่งโมเดล:</span><br><strong style="color:#F1F5F9;">{clean_rec}</strong> <span style="color:#38BDF8;">({prob_pct})</span></div><div class="market-compare-col"><span style="color:#94A3B8;">🌊 ฝั่งกระแสเงิน:</span><br><strong style="color:#F1F5F9;">ดัน{m_dir}</strong> <span style="color:#FBBF24;">({m_prob:.1%}{diff_str})</span></div></div>'''

        verdict_html = ""
        if is_pass_verdict:
            detail_sub = f' <span class="verdict-sep">—</span> <span class="verdict-detail">{v_detail or "โมเดลไม่มีฝั่งที่ได้เปรียบ"}</span>'
            verdict_html = f'''<div class="verdict-banner pass"><span class="verdict-badge">🎯 ฟันธง:</span> <strong class="verdict-title">ไม่มีไม้ (NEUTRAL)</strong>{detail_sub}</div>'''
        elif is_clash_sp:
            detail_sub = f' <span class="verdict-sep">—</span> <span class="verdict-detail">{v_detail or "ตลาดสวนทาง — ส่งเป็น paper tracking"}</span>'
            verdict_html = f'''<div class="verdict-banner pass"><span class="verdict-badge">⚠️ เตือน:</span> <strong class="verdict-title">ตลาดสวนทาง (Paper tracking)</strong>{detail_sub}</div>'''
        elif lm_sp.get('verdict') == 'CONFIRMED_ALIGNED' or v_title:
            detail_sub = f' <span class="verdict-sep">—</span> <span class="verdict-detail">{v_detail}</span>' if v_detail else ""
            verdict_html = f'''<div class="verdict-banner confirm"><span class="verdict-badge">🎯 ฟันธง:</span> <strong class="verdict-title">{v_title}</strong>{detail_sub}</div>'''

        callout_type = "warning" if (is_clash_sp or lm_sp.get('status') == 'STEAM_WARNING') else ("success" if lm_sp.get('status') == 'SHARP_CONFIRMATION' else "info")
        market_html = f'''<div class="market-callout {callout_type}"><div><strong>{badge_txt}:</strong> {detail_txt}</div>{compare_html}{verdict_html}</div>'''

    # Anomaly Callout (embedded inside card)
    anomaly_html = ""
    if is_anomaly:
        msg = anomaly_msg or "แต้มต่อห่างจากโมเดลเกิน 6 แต้ม (ข้อมูลต้นฤดูกาลผันผวน)"
        anomaly_html = f'''<div class="market-callout warning"><div style="display:flex;align-items:flex-start;gap:6px;"><span>⚠️</span><div><strong style="color:#FBBF24;">ระวังข้อมูลผันผวน:</strong> {msg}</div></div></div>'''

    # 6. Model Deep-Dive Metrics
    proj_margin = sp_res.get('projected_margin')
    raw_margin = sp_res.get('raw_projected_margin')
    ai_res = sp_res.get('ai_residual')
    anchor_sp = sp_res.get('anchor_spread', sp_val) or 0.0

    metrics_html = ""
    if proj_margin is not None:
        ai_val_str = f"{ai_res:+.1f} PTS" if (ai_res is not None and ai_res != 0.0) else "0.0 PTS (ปิดชั่วคราว)"
        raw_val_str = f"{raw_margin:+.1f} PTS" if raw_margin is not None else "-"
        m_w = sp_res.get('market_weight', 0.65)
        m_pct = int(round(m_w * 100))
        raw_pct = 100 - m_pct
        metrics_html = f'''<div class="model-metrics-grid"><div class="model-metric-item"><span class="model-metric-label">Market-Anchored</span><span class="model-metric-val pos">{proj_margin:+.1f} PTS</span><span class="model-metric-sub">ตลาด {anchor_sp:+.1f}×{m_pct}% + ดิบ×{raw_pct}%</span></div><div class="model-metric-item"><span class="model-metric-label">AI Tuned (CatBoost)</span><span class="model-metric-val">{ai_val_str}</span><span class="model-metric-sub">ปรับความล้า / B2B / ฟอร์ม</span></div><div class="model-metric-item"><span class="model-metric-label">Raw Model</span><span class="model-metric-val">{raw_val_str}</span><span class="model-metric-sub">โมเดลสถิติดั้งเดิม</span></div></div>'''

    # 7. Factors Drawer (embedded inside card)
    factors_html = ""
    if factors:
        factor_items = []
        for f in factors:
            d = f.get('direction', 'neutral')
            icon = t_dir(d, 'spread')
            n = f.get('name', '')
            v = f.get('value', '')
            badge_class = "dir-home" if d == 'home' else ("dir-away" if d == 'away' else "dir-neutral")
            factor_items.append(
                f'''<div class="factor-item"><div class="factor-header"><span class="factor-icon-badge {badge_class}">{icon}</span><span class="factor-name">{n}</span></div><div class="factor-val">{v}</div></div>'''
            )
        drawer_content = "".join(factor_items)
        factors_html = f'''<details class="factors-drawer"><summary><span class="drawer-arrow">▸</span> <span>ปัจจัยทางสถิติประกอบ</span> <span class="factors-count-pill">{len(factors)} ปัจจัย</span></summary><div class="factors-drawer-content">{drawer_content}</div></details>'''

    return f'''<div class="analysis-card"><div class="analysis-header"><span class="analysis-title">⚖️ วิเคราะห์ แต้มต่อ</span><span class="market-line-pill">เรตตลาด: {sp_line_pill}</span></div>{live_banner_html}{roles_html}<div class="{box_class}"><div class="hero-pick-row"><span class="hero-pick-text">🎯 {clean_rec}</span><div class="hero-pick-badges">{conf_badge}{edge_chip}</div></div><div class="win-prob-wrapper"><div class="win-prob-header"><span>โอกาสชนะทางสถิติ (Win Prob)</span><strong>{prob_pct}</strong></div><div class="custom-prob-bar"><div class="{fill_class}" style="width: {min(100.0, max(0.0, win_p * 100)):.1f}%;"></div></div></div></div>{market_html}{anomaly_html}{metrics_html}{factors_html}</div>'''


def _render_ou_analysis_card(ou_val, open_total, ou_res, rec_text, t_edge, win_p, is_clash_ou, is_live=False, live_proj=None, lm_data=None, is_anomaly=False, anomaly_msg="", factors=None, is_shadow=False):
    lm_data = lm_data or {}
    
    # 1. Consensus line pill
    if ou_val is not None:
        ou_line_pill = f"O/U {ou_val:.1f}"
    else:
        ou_line_pill = "ยังไม่ออกราคา"

    # 2. Market Line Movement Bar (Open vs Current - 2-row clean structured matchup)
    roles_html = ""
    if open_total is not None and ou_val is not None:
        move_diff = ou_val - open_total
        diff_sign = "+" if move_diff > 0 else ""
        if move_diff > 0:
            trend_class = "up"
            move_label = "▲ ดันสูงขึ้น"
            trend_text = f"{move_label} ({diff_sign}{move_diff:.1f})"
        elif move_diff < 0:
            trend_class = "down"
            move_label = "▼ ไหลต่ำลง"
            trend_text = f"{move_label} ({diff_sign}{move_diff:.1f})"
        else:
            trend_class = "flat"
            move_label = "คงที่"
            trend_text = f"{move_label} (0.0)"

        roles_html = f'''<div class="matchup-roles-card"><div class="matchup-role-row"><div class="matchup-team-side"><span class="role-pill neutral">📌 ราคาเปิด</span><span class="trend-chip flat">เรตแรกตลาด</span></div><span class="matchup-point-val open">{open_total:.1f}</span></div><div class="matchup-role-row"><div class="matchup-team-side"><span class="role-pill neutral">🎯 ปัจจุบัน</span><span class="trend-chip {trend_class}">{trend_text}</span></div><span class="matchup-point-val current">{ou_val:.1f}</span></div></div>'''
    elif ou_val is not None:
        roles_html = f'''<div class="matchup-roles-card"><div class="matchup-role-row"><div class="matchup-team-side"><span class="role-pill neutral">🎯 ปัจจุบัน</span><span class="matchup-sub-desc">Consensus Line</span></div><span class="matchup-point-val current">{ou_val:.1f}</span></div></div>'''

    # 3. Live Pace Banner if in-play
    live_banner_html = ""
    if is_live and live_proj:
        live_banner_html = f'''<div class="live-pace-banner"><span>⚡ <strong>Live Projected Total:</strong> {live_proj.get("proj_total", 0):.1f} PTS</span><span style="color:#94A3B8;">(Pace: {live_proj.get("scoring_rate", 0):.2f} pts/m)</span></div>'''

    # 4. Market Flow & Line Movement Context (Policy B: clash is a warning)
    lm_ou = ou_res.get('line_movement') or {}
    ou_verdict = lm_ou.get('verdict')
    is_clash_ou = is_clash_ou or (ou_verdict in ['CAPITAL_PRESERVATION', 'PASS', 'MOVE_CONFLICT'])
    is_pass_ou_verdict = (ou_res.get('recommendation') == 'NEUTRAL')

    # Hero Pick Box (pick stays visible; clash adds a caution badge, never hides it)
    is_strong = ('STRONG' in ou_res.get('recommendation', '') or 'มั่นใจมาก' in rec_text) and not is_pass_ou_verdict
    is_lean = ('LEAN' in ou_res.get('recommendation', '') or 'น่าสนใจ' in rec_text) and not is_pass_ou_verdict

    raw_clean_rec = rec_text.replace('(มั่นใจมาก)', '').replace('(น่าสนใจ)', '').replace('🔥', '').replace('📈', '').replace('📉', '').replace('🎯', '').strip()

    if is_shadow:
        conf_badge = '<span class="confidence-pill medium">🧪 O/U Shadow — ไม่ส่งเป็นไม้จริง</span>'
        box_class = "hero-pick-box"
        fill_class = "custom-prob-fill"
        clean_rec = raw_clean_rec
    elif is_pass_ou_verdict:
        conf_badge = '<span class="confidence-pill neutral">⚖️ ไม่มีไม้ / NEUTRAL</span>'
        box_class = "hero-pick-box"
        fill_class = "custom-prob-fill"
        clean_rec = "ไม่มีไม้ (NEUTRAL)"
    elif is_strong:
        conf_badge = '<span class="confidence-pill caution">⚠️ ตลาดสวนทาง</span>' if is_clash_ou else '<span class="confidence-pill high">🔥 มั่นใจมาก</span>'
        box_class = "hero-pick-box clash" if is_clash_ou else "hero-pick-box"
        fill_class = "custom-prob-fill clash" if is_clash_ou else "custom-prob-fill"
        clean_rec = raw_clean_rec
    elif is_lean:
        conf_badge = '<span class="confidence-pill caution">⚠️ ตลาดสวนทาง</span>' if is_clash_ou else '<span class="confidence-pill medium">⚡ น่าสนใจ</span>'
        box_class = "hero-pick-box clash" if is_clash_ou else "hero-pick-box"
        fill_class = "custom-prob-fill clash" if is_clash_ou else "custom-prob-fill"
        clean_rec = raw_clean_rec
    else:
        conf_badge = '<span class="confidence-pill neutral">⚖️ รอดู / สูสี</span>'
        box_class = "hero-pick-box"
        fill_class = "custom-prob-fill"
        clean_rec = raw_clean_rec

    prob_pct = f"{win_p * 100:.1f}%"
    edge_chip = f'<span class="edge-pill">Edge: {t_edge:+.1f} แต้ม</span>' if t_edge else ''

    # 5. Market Flow & Line Movement Callout
    lm_ou = ou_res.get('line_movement') or {}
    market_html = ""
    if lm_ou and lm_ou.get('badge'):
        badge_txt = lm_ou.get('badge', '')
        detail_txt = lm_ou.get('detail', '')
        m_prob = lm_ou.get('market_flow_prob')
        m_dir = lm_ou.get('market_flow_direction', '')
        diff_val = lm_ou.get('diff', 0.0)
        v_title = lm_ou.get('verdict_title', '')
        v_detail = lm_ou.get('verdict_detail', '')

        compare_html = ""
        if m_prob is not None and lm_ou.get('status') != 'NO_DATA':
            diff_str = f" ({diff_val:+.1f})" if abs(diff_val) >= 0.5 else ""
            compare_html = f'''<div class="market-compare-grid"><div class="market-compare-col"><span style="color:#94A3B8;">📊 ฝั่งโมเดล:</span><br><strong style="color:#F1F5F9;">{clean_rec}</strong> <span style="color:#38BDF8;">({prob_pct})</span></div><div class="market-compare-col"><span style="color:#94A3B8;">🌊 ฝั่งกระแสเงิน:</span><br><strong style="color:#F1F5F9;">ดัน{m_dir}</strong> <span style="color:#FBBF24;">({m_prob:.1%}{diff_str})</span></div></div>'''

        verdict_html = ""
        if is_shadow:
            verdict_html = f'''<div class="verdict-banner pass"><span class="verdict-badge">🧪 Shadow:</span> <strong class="verdict-title">ติดตาม CLV เท่านั้น (ไม่ส่งเป็นไม้จริง)</strong></div>'''
        elif is_pass_ou_verdict:
            detail_sub = f' <span class="verdict-sep">—</span> <span class="verdict-detail">{v_detail or "โมเดลไม่มีฝั่งที่ได้เปรียบ"}</span>'
            verdict_html = f'''<div class="verdict-banner pass"><span class="verdict-badge">🎯 ฟันธง:</span> <strong class="verdict-title">ไม่มีไม้ (NEUTRAL)</strong>{detail_sub}</div>'''
        elif is_clash_ou:
            detail_sub = f' <span class="verdict-sep">—</span> <span class="verdict-detail">{v_detail or "ตลาดสวนทาง — ส่งเป็น paper tracking"}</span>'
            verdict_html = f'''<div class="verdict-banner pass"><span class="verdict-badge">⚠️ เตือน:</span> <strong class="verdict-title">ตลาดสวนทาง (Paper tracking)</strong>{detail_sub}</div>'''
        elif lm_ou.get('verdict') == 'CONFIRMED_ALIGNED' or v_title:
            detail_sub = f' <span class="verdict-sep">—</span> <span class="verdict-detail">{v_detail}</span>' if v_detail else ""
            verdict_html = f'''<div class="verdict-banner confirm"><span class="verdict-badge">🎯 ฟันธง:</span> <strong class="verdict-title">{v_title}</strong>{detail_sub}</div>'''

        callout_type = "warning" if (is_clash_ou or lm_ou.get('status') == 'STEAM_WARNING') else ("success" if lm_ou.get('status') == 'SHARP_CONFIRMATION' else "info")
        market_html = f'''<div class="market-callout {callout_type}"><div><strong>{badge_txt}:</strong> {detail_txt}</div>{compare_html}{verdict_html}</div>'''

    # Anomaly Callout (embedded inside card)
    anomaly_html = ""
    if is_anomaly:
        msg = anomaly_msg or "ส่วนต่างแต้มห่างจากราคาเปิดเกิน 8 แต้ม (ข้อมูลต้นฤดูกาลผันผวน)"
        anomaly_html = f'''<div class="market-callout warning"><div style="display:flex;align-items:flex-start;gap:6px;"><span>⚠️</span><div><strong style="color:#FBBF24;">ระวังข้อมูลผันผวน:</strong> {msg}</div></div></div>'''

    # 6. Model Deep-Dive Metrics
    proj_total = ou_res.get('projected_total')
    raw_total = ou_res.get('raw_projected_total')
    ai_res = ou_res.get('ai_residual')
    anchor_used = ou_res.get('anchor_line') or ou_val or 0.0

    metrics_html = ""
    if proj_total is not None:
        ai_val_str = f"{ai_res:+.1f} PTS" if (ai_res is not None and ai_res != 0.0) else "0.0 PTS (ปิดชั่วคราว)"
        raw_val_str = f"{raw_total:.1f} PTS" if raw_total is not None else "-"
        m_w = ou_res.get('market_weight', 0.65)
        m_pct = int(round(m_w * 100))
        raw_pct = 100 - m_pct
        metrics_html = f'''<div class="model-metrics-grid"><div class="model-metric-item"><span class="model-metric-label">Market-Anchored</span><span class="model-metric-val pos">{proj_total:.1f} PTS</span><span class="model-metric-sub">ตลาด {anchor_used:.1f}×{m_pct}% + ดิบ×{raw_pct}%</span></div><div class="model-metric-item"><span class="model-metric-label">AI Tuned (CatBoost)</span><span class="model-metric-val">{ai_val_str}</span><span class="model-metric-sub">ปรับความล้า / B2B / สปีด</span></div><div class="model-metric-item"><span class="model-metric-label">Raw Model</span><span class="model-metric-val">{raw_val_str}</span><span class="model-metric-sub">โมเดลสถิติดั้งเดิม</span></div></div>'''

    # 7. Factors Drawer (embedded inside card)
    factors_html = ""
    if factors:
        factor_items = []
        for f in factors:
            d = f.get('direction', 'neutral')
            icon = t_dir(d, 'ou')
            n = f.get('name', '')
            v = f.get('value', '')
            badge_class = "dir-over" if d == 'over' else ("dir-under" if d == 'under' else "dir-neutral")
            factor_items.append(
                f'''<div class="factor-item"><div class="factor-header"><span class="factor-icon-badge {badge_class}">{icon}</span><span class="factor-name">{n}</span></div><div class="factor-val">{v}</div></div>'''
            )
        drawer_content = "".join(factor_items)
        factors_html = f'''<details class="factors-drawer"><summary><span class="drawer-arrow">▸</span> <span>ปัจจัยทางสถิติประกอบ</span> <span class="factors-count-pill">{len(factors)} ปัจจัย</span></summary><div class="factors-drawer-content">{drawer_content}</div></details>'''

    return f'''<div class="analysis-card"><div class="analysis-header"><span class="analysis-title">📊 วิเคราะห์ สูง/ต่ำ</span><span class="market-line-pill">เรตตลาด: {ou_line_pill}</span></div>{live_banner_html}{roles_html}<div class="{box_class}"><div class="hero-pick-row"><span class="hero-pick-text">🎯 {clean_rec}</span><div class="hero-pick-badges">{conf_badge}{edge_chip}</div></div><div class="win-prob-wrapper"><div class="win-prob-header"><span>โอกาสชนะทางสถิติ (Win Prob)</span><strong>{prob_pct}</strong></div><div class="custom-prob-bar"><div class="{fill_class}" style="width: {min(100.0, max(0.0, win_p * 100)):.1f}%;"></div></div></div></div>{market_html}{anomaly_html}{metrics_html}{factors_html}</div>'''



def check_slate_status(df: pd.DataFrame):
    """Checks if there are active in-progress games and whether all games are finished."""
    if df is None or df.empty or 'status' not in df.columns:
        return False, True
    statuses = [str(s).upper() for s in df['status'].tolist()]
    has_live = any(any(k in s for k in ['PROGRESS', 'LIVE', 'HALFTIME', 'IN_PLAY']) for s in statuses)
    all_final = len(statuses) > 0 and all('FINAL' in s for s in statuses)
    return has_live, all_final

def get_smart_scoreboard(date_val, force: bool = False) -> pd.DataFrame:
    """Intelligently caches scoreboard in session_state to prevent redundant network calls and UI freezing.
    - If date is in the past: permanent session cache (past scores never change).
    - If all games are FINAL: cached (no more live games today).
    - If no live games (upcoming): cached for 5 minutes.
    - If active live games: refreshed only every 8 seconds.
    """
    if 'scoreboard_cache' not in st.session_state:
        st.session_state['scoreboard_cache'] = {}

    d_str = date_val.strftime('%Y-%m-%d') if hasattr(date_val, 'strftime') else str(date_val)
    now_ts = time.time()
    cache_entry = st.session_state['scoreboard_cache'].get(d_str)

    curr_today = datetime.now(THAI_TZ).date()

    if not force and cache_entry is not None:
        cached_df = cache_entry['df']
        cached_ts = cache_entry['ts']
        has_live = cache_entry['has_live']
        all_final = cache_entry['all_final']

        # Past date: never re-fetch once loaded
        if date_val < curr_today:
            return cached_df

        # All games today are finished: do not re-fetch for at least 1 hour
        if all_final and (now_ts - cached_ts < 3600):
            return cached_df

        # No live games (e.g. upcoming): do not re-fetch for at least 5 minutes
        if not has_live and (now_ts - cached_ts < 300):
            return cached_df

        # Active live games: refresh if older than 8 seconds
        if has_live and (now_ts - cached_ts < 8):
            return cached_df

    # Fetch from ESPN collector
    df = espn.get_scoreboard_by_thai_date(date_val)
    has_live, all_final = check_slate_status(df)

    st.session_state['scoreboard_cache'][d_str] = {
        'df': df,
        'ts': now_ts,
        'has_live': has_live,
        'all_final': all_final
    }
    return df

# Sidebar
st.sidebar.header("📅 ตั้งค่าการค้นหา")
today_thai = datetime.now(THAI_TZ).date()
tomorrow_thai = today_thai + timedelta(days=1)

# Check today's game slate to determine smart default date
today_slate = get_smart_scoreboard(today_thai)
today_has_live, today_all_final = check_slate_status(today_slate)
today_is_finished = today_all_final and not today_slate.empty and not today_has_live

# Smart auto-switch to tomorrow if entering when today's games are already finished
if 'app_selected_date' not in st.session_state or st.session_state.get('app_date_sync_day') != today_thai:
    st.session_state['app_date_sync_day'] = today_thai
    if today_is_finished:
        st.session_state['app_selected_date'] = tomorrow_thai
        st.session_state['auto_forwarded_tomorrow'] = True
    else:
        st.session_state['app_selected_date'] = today_thai
        st.session_state['auto_forwarded_tomorrow'] = False

selected_date = st.sidebar.date_input(
    "เลือกวันที่แข่งขัน (เวลาไทย)",
    key="app_selected_date"
)
is_today = (selected_date == today_thai)
is_tomorrow = (selected_date == tomorrow_thai)

# Inspect initial slate status to disable auto-refresh if no live games
initial_slate = get_smart_scoreboard(selected_date)
has_live_games, all_games_final = check_slate_status(initial_slate)

auto_refresh = st.sidebar.toggle(
    "🔄 Live Auto-refresh (10s)",
    value=True,
    help="อัปเดตสกอร์สดและราคาต่อรองอัตโนมัติเฉพาะช่วงที่มีการแข่งขันสด"
)
if is_today and all_games_final:
    st.sidebar.caption("🏁 เกมวันนี้แข่งจบครบทุกคู่แล้ว (ระบบปิด Live Sync อัตโนมัติ)")
    if st.sidebar.button("⏭️ สลับไปดูวันพรุ่งนี้", use_container_width=True):
        st.session_state['app_selected_date'] = tomorrow_thai
        st.rerun()
elif is_tomorrow and today_is_finished:
    st.sidebar.caption("⏭️ เกมวันนี้จบครบแล้ว สลับมาดูวันพรุ่งนี้อัตโนมัติ")
elif not is_today:
    st.sidebar.caption("📅 ดูข้อมูลย้อนหลัง / ล่วงหน้า (ไม่มีการดึงข้อมูลสด)")
elif not has_live_games:
    st.sidebar.caption("⏳ ยังไม่มีคู่ที่กำลังแข่งสด (ระบบพักการรีเฟรช)")

st.sidebar.markdown("---")
if st.sidebar.button("🔄 อัปเดตฐานข้อมูลสถิติ (Refresh)"):
    progress = st.sidebar.progress(0, text="กำลังเตรียมการอัปเดตข้อมูล...")
    try:
        from main import _load_game_history
        from collectors.espn_collector import ESPNCollector
        from collectors.odds_collector import OddsCollector
        from config import resolve_team_info
        
        progress.progress(15, text="1/5 กำลังดึงผลการแข่งขันและตารางจาก ESPN...")
        collector_espn = ESPNCollector()
        _load_game_history(collector_espn)

        progress.progress(35, text="2/5 กำลังอัปเดตรายชื่อตัวเจ็บ (Injuries) ล่าสุดจาก ESPN...")
        collector_espn.get_injuries()

        progress.progress(55, text="3/5 กำลังดึงรายชื่อผู้เล่นสด (Active Rosters) ของทีมที่มีแข่งวันนี้...")
        sb_today = collector_espn.get_scoreboard_by_thai_date(selected_date)
        if not sb_today.empty:
            for _, g in sb_today.iterrows():
                for t_name in [g.get('home_team'), g.get('away_team')]:
                    t_info = resolve_team_info(t_name)
                    if t_info and 'espn_id' in t_info:
                        try:
                            collector_espn.get_team_roster(int(t_info['espn_id']))
                        except Exception:
                            pass
        
        progress.progress(75, text="4/5 กำลังอัปเดตราคาต่อรองและรายชื่อ 5 ตัวจริง (RotoWire)...")
        try:
            from collectors.rotowire_collector import RotoWireCollector
            RotoWireCollector().get_todays_lineups(force_refresh=True)
        except Exception:
            pass
        collector_odds = OddsCollector()
        collector_odds.get_odds_dataframe()
        
        progress.progress(90, text="5/5 กำลังล้างแคชและประมวลผลโมเดลใหม่...")
        st.cache_data.clear()
        st.cache_resource.clear()
        if 'scoreboard_cache' in st.session_state:
            st.session_state['scoreboard_cache'].clear()
        
        progress.progress(100, text="อัปเดตข้อมูลสำเร็จเรียบร้อย!")
        st.sidebar.success("อัปเดตข้อมูลสำเร็จ!")
        st.rerun()
    except Exception as exc:
        st.sidebar.error(f"อัปเดตข้อมูลล้มเหลว: {exc}")

# Load Data with Streamlit Caching
CACHE_VERSION_KEY = "v16_selfheal"

@st.cache_resource
def get_analyzer(cache_version: str = CACHE_VERSION_KEY, day_key: str = ""):
    """Build the analyzer once per process *and* per calendar day.

    The engine snapshots ESPN injuries and rosters, so reusing it across days
    serves yesterday's report. ``day_key`` forces a rebuild at the date boundary.
    """
    from processing.data_merger import DataMerger
    from processing.feature_engineering import FeatureEngineer
    from analysis.trend_analyzer import TrendAnalyzer
    from processing.player_rating import normalize_name

    merger = DataMerger()
    game_history = merger.load_all_games()
    if game_history is None or game_history.empty:
        raise RuntimeError(
            "ไม่พบข้อมูลเกมใน data/raw (espn_recent_games.csv / sdv_team_box.csv)"
        )

    # Advanced team stats are optional: a missing/corrupt file must not take
    # the whole app down.
    team_advanced = None
    advanced_path = 'data/raw/nba_api_advanced.csv'
    if os.path.exists(advanced_path):
        try:
            team_advanced = pd.read_csv(advanced_path)
            mtime = os.path.getmtime(advanced_path)
            team_advanced['snapshot_at'] = pd.to_datetime(mtime, unit='s', utc=True)
        except Exception as exc:
            logger.warning(f"Could not load advanced team stats: {exc}")
            team_advanced = None

    # Streamlit Cloud keeps imported modules alive across a code push. If a push
    # changed these modules, the cached copies stay stale: new kwargs/methods do
    # not exist and the app looks like it has no database until a manual reboot.
    # importlib.reload() refreshes a module in place, which keeps the parent
    # package attributes valid (unlike evicting sys.modules).
    import inspect
    try:
        if 'scheduled_dates' not in inspect.signature(FeatureEngineer.__init__).parameters:
            import processing.feature_engineering as _fe_mod
            _fe_mod = importlib.reload(_fe_mod)
            FeatureEngineer = _fe_mod.FeatureEngineer
            logger.warning("Reloaded stale processing.feature_engineering module")
    except (TypeError, ValueError) as exc:
        logger.warning(f"Could not inspect FeatureEngineer signature: {exc}")

    # The ESPN calendar only sharpens the freshness gate; without it the app
    # can still render, so never let a network hiccup block startup.
    collector = espn
    try:
        if not hasattr(collector, 'get_scheduled_slate_dates'):
            import collectors.espn_collector as _espn_mod
            _espn_mod = importlib.reload(_espn_mod)
            collector = _espn_mod.ESPNCollector()
            logger.warning("Reloaded stale collectors.espn_collector module")
        scheduled_dates = collector.get_scheduled_slate_dates()
    except Exception as exc:
        logger.warning(f"Could not load ESPN slate calendar: {exc}")
        scheduled_dates = set()

    fe_kwargs = {"team_advanced": team_advanced}
    try:
        if 'scheduled_dates' in inspect.signature(FeatureEngineer.__init__).parameters:
            fe_kwargs['scheduled_dates'] = scheduled_dates
        else:
            logger.warning(
                "FeatureEngineer still has no scheduled_dates support; "
                "serving with the legacy freshness gate."
            )
    except (TypeError, ValueError):
        fe_kwargs['scheduled_dates'] = scheduled_dates

    fe = FeatureEngineer(game_history, **fe_kwargs)
    return TrendAnalyzer(fe)

@st.cache_data(ttl=10)
def get_cached_line_movement(game_id: str):
    """Fetch line movement with 10-second caching for real-time live odds."""
    if not game_id or not hasattr(espn, 'get_game_line_movement'):
        return {}
    return espn.get_game_line_movement(str(game_id))

@st.cache_data(ttl=300)
def get_cached_analysis(_analyzer, home_team, away_team, spread_line, over_under_line, open_spread, open_line, is_live=False, cache_version=CACHE_VERSION_KEY):
    """Cache computationally heavy matchup simulation for 5 minutes."""
    try:
        return _analyzer.full_matchup_analysis(
            home_team=home_team, away_team=away_team, 
            spread_line=spread_line, over_under_line=over_under_line,
            open_spread=open_spread, open_line=open_line,
            is_live=is_live
        )
    except TypeError as e:
        if "unexpected keyword argument 'is_live'" in str(e):
            return _analyzer.full_matchup_analysis(
                home_team=home_team, away_team=away_team, 
                spread_line=spread_line, over_under_line=over_under_line,
                open_spread=open_spread, open_line=open_line
            )
        raise

try:
    analyzer = get_analyzer(CACHE_VERSION_KEY, datetime.now(THAI_TZ).strftime('%Y-%m-%d'))
except Exception as e:
    logger.exception("Analyzer initialization failed")
    st.error(
        "⚠️ โหลดฐานข้อมูลสถิติไม่สำเร็จ: "
        f"{type(e).__name__}: {e}\n\n"
        "ลองกด 'อัปเดตฐานข้อมูลสถิติ' ที่แถบด้านซ้ายอีกครั้ง "
        "หรือถ้าเพิ่งอัปเดตโค้ด ให้ Reboot แอปจาก Manage app แล้วโหลดหน้าใหม่ครับ"
    )
    with st.expander("🔧 รายละเอียดข้อผิดพลาด (สำหรับผู้ดูแลระบบ)"):
        st.code(traceback.format_exc(), language="text")
    st.stop()

# Only auto-refresh if it is today AND there are ACTUAL LIVE GAMES currently in progress!
# If all games are final or there are no live games, DO NOT poll every 10 seconds!
should_auto_refresh = auto_refresh and is_today and has_live_games
refresh_interval = 10 if should_auto_refresh else None

@st.fragment(run_every=refresh_interval)
def render_game_slate(selected_date, is_live_refresh):
    if is_today and has_live_games:
        now_badge = f'<div class="matchday-sync live">⚡ Live In-Play: {datetime.now(THAI_TZ).strftime("%H:%M:%S")} น.</div>'
    elif is_today and all_games_final:
        now_badge = '<div class="matchday-sync final">🏁 ทุกคู่แข่งจบแล้ว (ไม่มีเกมสด)</div>'
    elif is_tomorrow and today_is_finished:
        now_badge = '<div class="matchday-sync upcoming">⏭️ เกมวันนี้แข่งจบแล้ว — กำลังแสดงโปรแกรมวันถัดไป</div>'
    elif not is_today:
        now_badge = '<div class="matchday-sync history">📅 ข้อมูลการแข่งขันย้อนหลัง / ล่วงหน้า</div>'
    else:
        now_badge = ''

    st.markdown(f"""
    <div class="matchday-bar">
        <div class="matchday-title">📅 โปรแกรมการแข่งขันวันที่ {selected_date.strftime('%d/%m/%Y')} (เวลาไทย)</div>
        {now_badge}
    </div>
    """, unsafe_allow_html=True)

    if is_today and all_games_final:
        col_msg, col_act = st.columns([3, 2])
        with col_msg:
            st.info("🏁 ทุกคู่ของวันนี้แข่งจบหมดแล้ว ไม่มีเกมสด")
        with col_act:
            if st.button("⏭️ ไปยังโปรแกรมวันพรุ่งนี้", use_container_width=True, type="primary"):
                st.session_state['app_selected_date'] = tomorrow_thai
                st.rerun()


    with st.spinner("กำลังประมวลผลการวิเคราะห์..."):
        scoreboard = get_smart_scoreboard(selected_date)
        if scoreboard.empty:
            st.info(f"ไม่มีโปรแกรมแข่งขันในวันที่ {selected_date.strftime('%d/%m/%Y')} (เวลาไทย) ครับ")
        else:
            # Single-writer architecture: web app is read-only.
            # Ledger records and auto-grading are handled exclusively by background alert workflows.

            def is_team_match(abbr, full_name):
                if not abbr or not full_name: return False
                abbr_info = resolve_team_info(abbr)
                full_info = resolve_team_info(full_name)
                if abbr_info and full_info:
                    return abbr_info.get('abbreviation') == full_info.get('abbreviation')
                return abbr.strip().lower() == full_name.strip().lower()

            for _, game in scoreboard.iterrows():
                raw_home = game.get('home_team', 'Unknown')
                raw_away = game.get('away_team', 'Unknown')
                home = normalize_team_name(raw_home) or raw_home
                away = normalize_team_name(raw_away) or raw_away
            
                # Fetch from cache
                gid = game.get('game_id')
                odds_data = fetch_game_odds_compat(
                    odds_coll, home, away,
                    str(gid) if gid else None
                )
                c_spread, c_total = odds_coll.get_consensus_lines(odds_data)
            
                # Fallback to ESPN if missing
                raw_spread = game.get('spread')
                ou = game.get('over_under')
            
                sp_val = calculate_home_spread(raw_spread, home, away)
                ou_val = float(ou) if pd.notna(ou) else None
            
                # Prefer odds consensus lines
                if c_spread is not None: sp_val = c_spread
                if c_total is not None: ou_val = c_total
            
                # Fetch Line Movement from ESPN (cached 10 min)
                lm_data = get_cached_line_movement(str(gid)) if gid else {}
                open_total = lm_data.get('open_total')
                open_spread = lm_data.get('open_spread')

                # Fallback to ESPN pickcenter (close or open) if scoreboard/Odds API missing odds
                if sp_val is None:
                    if lm_data.get('current_spread') is not None:
                        sp_val = lm_data.get('current_spread')
                    elif lm_data.get('open_spread') is not None:
                        sp_val = lm_data.get('open_spread')

                if ou_val is None:
                    if lm_data.get('current_total') is not None:
                        ou_val = lm_data.get('current_total')
                    elif lm_data.get('open_total') is not None:
                        ou_val = lm_data.get('open_total')

                st_raw = str(game.get('status', ''))
                is_live = 'PROGRESS' in st_raw.upper() or 'LIVE' in st_raw.upper()

                # Analyze (with 5-minute cache to make 10s refreshes instant)
                analysis = get_cached_analysis(
                    analyzer,
                    home_team=home, away_team=away, 
                    spread_line=sp_val, over_under_line=ou_val,
                    open_spread=open_spread, open_line=open_total,
                    is_live=is_live,
                    cache_version=f"{CACHE_VERSION_KEY}:{datetime.now(THAI_TZ).strftime('%Y-%m-%d')}",
                )
            
                sp_feat = (analysis.get('spread') or {}).get('features') or {}
                ou_feat = (analysis.get('over_under') or {}).get('features') or {}
                m_feat = sp_feat or ou_feat or analysis.get('features') or {}
                h_st = m_feat.get('home_lineup_status')
                a_st = m_feat.get('away_lineup_status')
                lineup_tag = " [Confirmed ✅]" if (h_st == 'Confirmed' and a_st == 'Confirmed') else ""

                thai_time_str = game.get('thai_time')
                status_pill = "🏁 จบเกม" if 'FINAL' in st_raw.upper() else ("🔴 LIVE" if is_live else f"⏰ {thai_time_str} น." if thai_time_str else "TBD")
                lineup_pill = " • ✅ Lineup" if (h_st == 'Confirmed' and a_st == 'Confirmed') else ""
            
                with st.expander(f"🏀 {away} @ {home}  •  {status_pill}{lineup_pill}", expanded=True):
                    # --- MATCH INFO (Kickoff time & Venue) ---
                    venue_str = game.get('venue') or 'TBD'
                    full_time_display = game.get('thai_time_display') or ''
                    time_html = f'<div class="meta-item">🕒 <span class="time-highlight">{full_time_display}</span></div>' if full_time_display else ''
                    venue_html = f'<div class="meta-item">📍 {venue_str}</div>' if venue_str else ''
                    render_html(f'<div class="match-meta-strip">{time_html}{venue_html}</div>')

                    # --- SPORTS SCOREBOARD BANNER (frontend-design) ---
                    # Only games that are live or genuinely final may show a score.
                    # Upcoming games arrive with placeholder 0-0 scores, which used
                    # to be rendered as "FINAL 0-0" and looked like a broken slate.
                    h_score = game.get('home_score')
                    a_score = game.get('away_score')
                    is_final = 'FINAL' in st_raw.upper()
                    if (is_live or is_final) and pd.notna(h_score) and pd.notna(a_score) and str(h_score).strip() != '' and str(a_score).strip() != '':
                        try:
                            h_pts = int(float(h_score))
                            a_pts = int(float(a_score))
                            total_pts = h_pts + a_pts
                            h_winner = " winner" if h_pts > a_pts else ""
                            a_winner = " winner" if a_pts > h_pts else ""
                        
                            if is_live:
                                c_detail = str(game.get('clock_detail') or (f"Q{game.get('period', '')} {game.get('clock', '')}".strip())).strip()
                                status_html = f'<span class="scoreboard-badge live">🔴 LIVE {c_detail}</span>'
                                lead = h_pts - a_pts
                                lead_str = f"{home} +{lead}" if lead > 0 else (f"{away} +{-lead}" if lead < 0 else "เสมอกัน")
                                sub_info = f'สถานะ: <strong>{lead_str}</strong>'
                            else:
                                status_html = '<span class="scoreboard-badge final">🏁 FINAL</span>'
                                sub_info = f'ผู้ชนะ: <strong>{home if h_pts > a_pts else away}</strong>'

                            render_html(f"""
                            <div class="scoreboard-banner">
                                <div class="scoreboard-status-bar">
                                    {status_html}
                                    <span style="font-size: 0.78rem; color: #94A3B8;">NBA Game</span>
                                </div>
                                <div class="scoreboard-teams">
                                    <div class="score-team-box">
                                        <span class="score-team-name">{away}</span>
                                        <span class="score-team-pts{a_winner}">{a_pts}</span>
                                    </div>
                                    <div class="score-vs-divider">-</div>
                                    <div class="score-team-box">
                                        <span class="score-team-name">{home}</span>
                                        <span class="score-team-pts{h_winner}">{h_pts}</span>
                                    </div>
                                </div>
                                <div class="scoreboard-footer">
                                    <div>{sub_info}</div>
                                    <div>แต้มรวมจริง: <strong>{total_pts} PTS</strong></div>
                                </div>
                            </div>
                            """)
                        except Exception:
                            pass
                
                    # --- TEAM PROFILES BAR (Head-to-Head Comparison) ---
                    if 'home_profile' in analysis and 'away_profile' in analysis:
                        hp = analysis['home_profile']
                        ap = analysis['away_profile']
                        h_rec = f"{hp['wins']}-{hp['losses']}"
                        a_rec = f"{ap['wins']}-{ap['losses']}"
                        render_html(f"""
                        <div class="team-form-grid">
                            <div class="team-form-card away">
                                <div class="team-form-header">
                                    <span class="team-role-tag">เยือน</span>
                                    <span class="team-name-label">{away}</span>
                                </div>
                                <div class="team-stat-badges">
                                    <span class="stat-chip record">สถิติ {a_rec}</span>
                                    <span class="stat-chip scoring">{ap['avg_points_scored']:.1f} PTS/G</span>
                                </div>
                            </div>
                            <div class="team-form-vs-badge">VS</div>
                            <div class="team-form-card home">
                                <div class="team-form-header">
                                    <span class="team-name-label">{home}</span>
                                    <span class="team-role-tag home">เหย้า</span>
                                </div>
                                <div class="team-stat-badges">
                                    <span class="stat-chip record">สถิติ {h_rec}</span>
                                    <span class="stat-chip scoring">{hp['avg_points_scored']:.1f} PTS/G</span>
                                </div>
                            </div>
                        </div>
                        """)

                    # --- INJURY REPORT CARD ---
                    spread_dict = analysis.get('spread') or {}
                    ou_dict = analysis.get('over_under') or {}
                    feat = spread_dict.get('features') or ou_dict.get('features') or analysis.get('features') or {}
                    h_inj = feat.get('home_injuries', [])
                    a_inj = feat.get('away_injuries', [])
                    if h_inj or a_inj:
                        def _render_chips(inj_list):
                            return "".join(f'<span class="inj-player-chip">🏥 {p}</span>' for p in inj_list)
                        away_chips = f"<div><strong style='color:#E2E8F0;'>{away}:</strong> {_render_chips(a_inj)}</div>" if a_inj else ""
                        home_chips = f"<div style='margin-top: 4px;'><strong style='color:#E2E8F0;'>{home}:</strong> {_render_chips(h_inj)}</div>" if h_inj else ""
                        render_html(f"""
                        <div class="injury-card">
                            <div class="injury-card-title">🏥 ผู้เล่นบาดเจ็บ / พักแข่ง (Injury Report)</div>
                            {away_chips}
                            {home_chips}
                        </div>
                        """)

                    # Lineup status & 5 starters
                    h_lineup_st = feat.get('home_lineup_status', 'Unconfirmed')
                    a_lineup_st = feat.get('away_lineup_status', 'Unconfirmed')
                    h_inj_as_of = feat.get('home_injuries_as_of', '')
                    a_inj_as_of = feat.get('away_injuries_as_of', '')

                    # Warn when an unconfirmed projection is also missing several
                    # players: that combination is where bench names get shown as
                    # starters while the real five are still being decided.
                    unconfirmed_teams = [
                        f"{label} ({l_status}, {len(inj)} คน)"
                        for label, l_status, inj in (
                            (away, a_lineup_st, a_inj),
                            (home, h_lineup_st, h_inj),
                        )
                        if l_status != 'Confirmed' and len(inj) >= 3
                    ]
                    if unconfirmed_teams:
                        st.warning(
                            "⚠️ ตัวจริงยังไม่ยืนยันและมีผู้เล่นบาดเจ็บหลายคน: "
                            + ", ".join(unconfirmed_teams)
                            + " — ชุดที่แสดงอยู่อาจเปลี่ยนก่อนเกมเริ่ม"
                        )

                    h_starters = feat.get('home_starters', [])
                    a_starters = feat.get('away_starters', [])
                    if h_starters or a_starters:
                        pos_map = get_espn_position_map()

                        stats_map, injuries_map = get_player_stats_and_injuries_map(h_inj_as_of or a_inj_as_of)

                        sorted_a = format_and_sort_starters(a_starters, pos_map, stats_map, injuries_map) if a_starters else []

                        sorted_h = format_and_sort_starters(h_starters, pos_map, stats_map, injuries_map) if h_starters else []


                        def _render_starter_card(team_label, s_list, l_status, injuries_as_of=""):

                            if not s_list: return ""

                            pill_color = "rgba(16, 185, 129, 0.2)" if l_status == 'Confirmed' else "rgba(245, 158, 11, 0.2)"

                            pill_text_color = "#34D399" if l_status == 'Confirmed' else "#FBBF24"

                            pill_html = f'<span style="font-size:0.7rem; padding:1px 6px; border-radius:4px; background:{pill_color}; color:{pill_text_color}; font-weight:700;">{l_status}</span>'

                            as_of_html = (
                                f'<div style="margin-top:6px; font-size:0.68rem; color:#94A3B8;">'
                                f'🕒 ข้อมูลบาดเจ็บ ณ {injuries_as_of}</div>'
                                if injuries_as_of else ""
                            )


                            rows_html = "".join(
                                f'<div class="starter-row">'
                                f'<span class="pos-badge pos-{s["position"].lower()}">{s["position"]}</span>'
                                f'<span class="starter-name" title="{s["name"]}' + (f' | {s["stat_chip"]}' if s.get("stat_chip") else "") + f'">{s["name"]}</span>'
                                f'<span class="starter-status-badge {s["status_class"]}" title="{s.get("status_desc", s["status_code"])}">{s["status_icon"]} {s["status_code"]}</span>'
                                f'</div>'
                                for s in s_list
                            )

                            return f'<div class="starting5-card"><div class="starting5-header"><span>🏀 5 ตัวจริง {team_label}</span>{pill_html}</div><div class="starting5-list">{rows_html}</div>{as_of_html}</div>'

                        sc_col1, sc_col2 = st.columns(2)
                        with sc_col1:
                            if sorted_a:
                                render_html(_render_starter_card(away, sorted_a, a_lineup_st, a_inj_as_of))
                        with sc_col2:
                            if sorted_h:
                                render_html(_render_starter_card(home, sorted_h, h_lineup_st, h_inj_as_of))
                
                    st.divider()

                    live_proj = calculate_live_pace_projection(
                        game.get('period'), game.get('clock'), h_score, a_score,
                        pregame_total=ou_val, pregame_spread=sp_val
                    ) if is_live else None

                    pub_gate = resolve_analysis(analysis) if analysis else {}

                    col1, col2 = st.columns(2)
                
                    # Spread Column (Primary on mobile & desktop)
                    with col1:
                        sp_res = analysis.get('spread')
                        if sp_res:
                            # In-play Live Evaluation: compare live projected margin vs current live spread
                            live_eval_sp = None
                            if is_live and live_proj and evaluate_live_pick:
                                live_s = lm_data.get('live_spread')
                                effective_sp_line = live_s if live_s is not None else sp_val
                                rem_mins = live_proj.get('rem_mins', max(0.0, live_proj.get('target_mins', 48.0) - live_proj.get('elapsed_mins', 0.0)))
                                if effective_sp_line is not None:
                                    live_eval_sp = evaluate_live_pick(
                                        live_proj['proj_margin'],
                                        current_line=effective_sp_line,
                                        bet_type='spread',
                                        rem_mins=rem_mins,
                                        home_team=home,
                                        away_team=away
                                    )

                            if live_eval_sp:
                                rec_text = live_eval_sp['rec_text']
                                c_edge = live_eval_sp['edge']
                                win_p = live_eval_sp['win_prob']
                                ev_val = live_eval_sp['ev']
                                edge_pct_val = live_eval_sp['edge_pct']
                                q_kelly = live_eval_sp['quarter_kelly']
                                fair_p = live_eval_sp['fair_prob']
                                is_bet_live_sp = live_eval_sp['is_bet']
                                rec_tag = " (Live In-Play)"
                            else:
                                rec_text = t_rec(sp_res['recommendation'], spread_line=sp_val, home_team=home, away_team=away)
                                c_edge = sp_res.get('cover_edge', 0.0)
                                win_p = sp_res.get('win_prob', 0.5)
                                ev_val = sp_res.get('ev', 0.0)
                                edge_pct_val = sp_res.get('edge_pct', 0.0)
                                q_kelly = sp_res.get('kelly_quarter', 0.0)
                                fair_p = sp_res.get('fair_prob', 0.5)
                                is_bet_live_sp = sp_res.get('recommendation') != 'NEUTRAL' and ev_val is not None
                                rec_tag = ""

                            is_clash_sp = bool(pub_gate.get('spread', {}).get('clash')) and not is_live

                            # Render the modern, structured Spread Analysis Card
                            render_html(_render_spread_analysis_card(
                                home=home,
                                away=away,
                                sp_val=sp_val,
                                open_spread=open_spread,
                                sp_res=sp_res,
                                rec_text=rec_text,
                                c_edge=c_edge,
                                win_p=win_p,
                                is_clash_sp=is_clash_sp,
                                is_live=is_live,
                                live_proj=live_proj,
                                lm_data=lm_data,
                                is_anomaly=bool(sp_res.get('is_anomaly')),
                                anomaly_msg="แต้มต่อห่างจากโมเดลเกิน 6 แต้ม (ข้อมูลต้นฤดูกาลผันผวน)",
                                factors=sp_res.get('factors')
                            ))

                            # --- QUANTITATIVE VALUE & KELLY METRICS ---
                            if is_bet_live_sp:
                                m_col1, m_col2 = st.columns(2)
                                with m_col1:
                                    ev_delta_color = "normal" if ev_val >= 0 else "inverse"
                                    st.metric("Expected Value (+EV)", f"{ev_val:+.1%}", delta=f"{edge_pct_val:+.1f}% Edge", delta_color=ev_delta_color)
                                with m_col2:
                                    st.metric("Market Fair Prob", f"{fair_p:.1%}", help="คำนวณผ่าน De-vigging ถอดค่าน้ำของตลาดออก (ราคาที่ตลาดมองว่ายุติธรรม)")
                                if is_clash_sp:
                                    st.info("💡 **คำแนะนำบริหารหน้าตัก (Kelly):** ลงทุน **0.0%** (ข้ามคู่ที่มีสัญญาณขัดแย้งกับตลาด)")
                                elif q_kelly > 0:
                                    st.info(f"💡 **คำแนะนำบริหารหน้าตัก{'สด ' if live_eval_sp else ''}(Kelly):** ลงทุน **{q_kelly*100:.1f}%** ของพอร์ต (1/4 Kelly)")

                            # --- LINE SHOPPING SPREAD ---
                            if odds_data and ('STRONG' in sp_res['recommendation'] or 'LEAN' in sp_res['recommendation']):
                                is_home = 'HOME' in sp_res['recommendation'].upper()
                                pick_team = home if is_home else away
                            
                                b_book = "N/A"
                                b_val = -999  # Always want highest spread
                                b_price = ""
                            
                                for bookie, spreads in odds_data.get('spreads', {}).items():
                                    if is_home and 'home' in spreads:
                                        h_val = spreads['home']
                                        if h_val is not None and h_val > b_val:
                                            b_val, b_book, b_price = h_val, bookie, spreads.get('home_price', '')
                                    elif not is_home and 'away' in spreads:
                                        a_val = spreads['away']
                                        if a_val is not None and a_val > b_val:
                                            b_val, b_book, b_price = a_val, bookie, spreads.get('away_price', '')
                                        
                                if b_book != "N/A":
                                    if is_clash_sp:
                                        st.caption(f"🛒 **Line Watch:** ราคาตลาดดีที่สุดขณะนี้คือ {pick_team} {b_val} ที่ {b_book.upper()} — เฝ้าระวัง")
                                    else:
                                        st.success(f"🛒 **Line Shopping:** ควรแทง {pick_team} {b_val} ที่ **{b_book.upper()}** (ค่าน้ำ {b_price})")
                        else:
                            st.write("ไม่สามารถวิเคราะห์ได้เนื่องจากไม่มีราคา")
                    # O/U Column (Secondary)
                    with col2:
                        ou_res = analysis.get('over_under')
                        if ou_res:
                            # In-play Live Evaluation: compare live projected final vs current live line
                            live_eval_ou = None
                            if is_live and live_proj and evaluate_live_pick:
                                live_t = lm_data.get('live_total')
                                effective_ou_line = live_t if live_t is not None else ou_val
                                rem_mins = live_proj.get('rem_mins', max(0.0, live_proj.get('target_mins', 48.0) - live_proj.get('elapsed_mins', 0.0)))
                                if effective_ou_line is not None:
                                    live_eval_ou = evaluate_live_pick(
                                        live_proj['proj_total'],
                                        current_line=effective_ou_line,
                                        bet_type='total',
                                        rem_mins=rem_mins
                                    )

                            if live_eval_ou:
                                rec_text = live_eval_ou['rec_text']
                                t_edge = live_eval_ou['edge']
                                win_p = live_eval_ou['win_prob']
                                ev_val = live_eval_ou['ev']
                                edge_pct_val = live_eval_ou['edge_pct']
                                q_kelly = live_eval_ou['quarter_kelly']
                                fair_p = live_eval_ou['fair_prob']
                                is_bet_live = live_eval_ou['is_bet']
                                rec_tag = " (Live In-Play)"
                            else:
                                rec_text = t_rec(ou_res['recommendation'])
                                t_edge = ou_res.get('total_edge', 0.0)
                                win_p = ou_res.get('win_prob', 0.5)
                                ev_val = ou_res.get('ev', 0.0)
                                edge_pct_val = ou_res.get('edge_pct', 0.0)
                                q_kelly = ou_res.get('kelly_quarter', 0.0)
                                fair_p = ou_res.get('fair_prob', 0.5)
                                is_bet_live = ou_res.get('recommendation') != 'NEUTRAL' and ev_val is not None
                                rec_tag = ""

                            is_clash_ou = bool(pub_gate.get('over_under', {}).get('clash')) and not is_live
                            raw_ou_rec = str(ou_res.get('recommendation') or '').upper()
                            ou_shadow = (
                                not is_live
                                and ('STRONG' in raw_ou_rec or 'LEAN' in raw_ou_rec)
                                and not bool(pub_gate.get('over_under', {}).get('is_published'))
                            )

                            # Render the modern, structured Over/Under Analysis Card
                            render_html(_render_ou_analysis_card(
                                ou_val=ou_val,
                                open_total=open_total,
                                ou_res=ou_res,
                                rec_text=rec_text,
                                t_edge=t_edge,
                                win_p=win_p,
                                is_clash_ou=is_clash_ou,
                                is_live=is_live,
                                live_proj=live_proj,
                                lm_data=lm_data,
                                is_anomaly=bool(ou_res.get('is_anomaly')),
                                anomaly_msg="ส่วนต่างแต้มห่างจากราคาเปิดเกิน 8 แต้ม (ข้อมูลต้นฤดูกาลผันผวน)",
                                factors=ou_res.get('factors'),
                                is_shadow=ou_shadow
                            ))

                            # --- QUANTITATIVE VALUE & KELLY METRICS ---
                            if is_bet_live and not ou_shadow:
                                m_col1, m_col2 = st.columns(2)
                                with m_col1:
                                    ev_delta_color = "normal" if ev_val >= 0 else "inverse"
                                    st.metric("Expected Value (+EV)", f"{ev_val:+.1%}", delta=f"{edge_pct_val:+.1f}% Edge", delta_color=ev_delta_color)
                                with m_col2:
                                    st.metric("Market Fair Prob", f"{fair_p:.1%}", help="คำนวณผ่าน De-vigging ถอดค่าน้ำของตลาดออก (ราคาที่ตลาดมองว่ายุติธรรม)")
                                if is_clash_ou:
                                    st.info("💡 **คำแนะนำบริหารหน้าตัก (Kelly):** ลงทุน **0.0%** (ข้ามคู่ที่มีสัญญาณขัดแย้งกับตลาด)")
                                elif q_kelly > 0:
                                    st.info(f"💡 **คำแนะนำบริหารหน้าตัก{'สด ' if live_eval_ou else ''}(Kelly):** ลงทุน **{q_kelly*100:.1f}%** ของพอร์ต (1/4 Kelly)")

                            # --- LINE SHOPPING O/U ---
                            if odds_data and not ou_shadow and ('STRONG' in ou_res['recommendation'] or 'LEAN' in ou_res['recommendation']):
                                is_over = 'OVER' in ou_res['recommendation'].upper()
                                b_book = "N/A"
                                b_val = -999 if is_over else 999
                                b_price = ""
                                for bookie, totals in odds_data.get('totals', {}).items():
                                    if is_over and 'over' in totals:
                                        o_val = totals['over']
                                        if o_val is not None and (b_val == -999 or o_val < b_val):
                                            b_val, b_book, b_price = o_val, bookie, totals.get('over_price', '')
                                    elif not is_over and 'under' in totals:
                                        u_val = totals['under']
                                        if u_val is not None and (b_val == 999 or u_val > b_val):
                                            b_val, b_book, b_price = u_val, bookie, totals.get('under_price', '')
                                if b_book != "N/A":
                                    if is_clash_ou:
                                        st.caption(f"🛒 **Line Watch:** ราคาตลาดดีที่สุดขณะนี้คือ {b_book.upper()} ({b_val}) — เฝ้าระวัง")
                                    else:
                                        st.success(f"🛒 **Line Shopping:** ควรแทง {'สูง' if is_over else 'ต่ำ'} {b_val} ที่ **{b_book.upper()}** (ค่าน้ำ {b_price})")
                        else:
                            st.write("ไม่สามารถวิเคราะห์ได้เนื่องจากไม่มีราคา")
                    



def _render_daily_recap_card(filter_date: str, daily_ledger: pd.DataFrame, d_stats: Dict[str, Any]) -> str:
    """Renders a beautiful, mobile-responsive recap card separating Spread and Over/Under performance for a date."""
    total_games = len(daily_ledger)
    graded_games = d_stats.get('graded_games', 0)
    pending_games = d_stats.get('pending_games', 0)

    # Spread metrics
    sp = d_stats.get('spread', {})
    sp_wins = sp.get('wins', 0)
    sp_losses = sp.get('losses', 0)
    sp_pushes = sp.get('pushes', 0)
    sp_wr = sp.get('win_rate', 0.0)
    sp_units = sp.get('net_units', 0.0)
    sp_roi = sp.get('roi_pct', 0.0)
    sp_bets = sp.get('bets', 0)

    # O/U metrics: STRONG only. LEAN O/U is shadow and never counted here.
    ou = d_stats.get('strong_ou', {})
    ou_wins = ou.get('wins', 0)
    ou_losses = ou.get('losses', 0)
    ou_pushes = ou.get('pushes', 0)
    ou_wr = ou.get('win_rate', 0.0)
    ou_units = ou.get('net_units', 0.0)
    ou_roi = ou.get('roi_pct', 0.0)
    ou_bets = ou.get('bets', 0)

    # Overall metrics
    ov = d_stats.get('overall', {})
    ov_wins = ov.get('wins', 0)
    ov_losses = ov.get('losses', 0)
    ov_pushes = ov.get('pushes', 0)
    ov_wr = ov.get('win_rate', 0.0)
    ov_units = ov.get('net_units', 0.0)
    ov_roi = ov.get('roi_pct', 0.0)
    ov_bets = ov.get('bets', 0)

    # Subsets (Strong)
    s_sp = d_stats.get('strong_spread', {})

    def _get_wr_class(wr: float, bets: int) -> str:
        if bets == 0:
            return 'empty'
        if wr >= 52.4:
            return 'win'
        if wr >= 48.0:
            return 'even'
        return 'loss'

    def _get_unit_class(units: float) -> str:
        if units > 0.01:
            return 'pos'
        if units < -0.01:
            return 'neg'
        return 'neutral'

    ov_cls = _get_unit_class(ov_units)
    sp_wr_cls = _get_wr_class(sp_wr, sp_bets)
    ou_wr_cls = _get_wr_class(ou_wr, ou_bets)
    sp_u_cls = _get_unit_class(sp_units)
    ou_u_cls = _get_unit_class(ou_units)

    sp_strong_info = f' • เน้น: {s_sp.get("wins", 0)}W-{s_sp.get("losses", 0)}L' if s_sp.get('bets', 0) > 0 else ''
    ou_strong_info = ''

    sp_push_html = f'<span class="wl-div">-</span><span class="wl-p">{sp_pushes}P</span>' if sp_pushes > 0 else ''
    ou_push_html = f'<span class="wl-div">-</span><span class="wl-p">{ou_pushes}P</span>' if ou_pushes > 0 else ''
    ov_push_str = f' - {ov_pushes}P' if ov_pushes > 0 else ''

    pending_chip = f'<span class="daily-meta-chip pending">⏳ รอผล {pending_games} คู่</span>' if pending_games > 0 else ''

    def _render_bar(wr: float, bets: int, is_spread: bool) -> str:
        if bets == 0:
            return '<div class="daily-prog-bar"><div class="daily-prog-seg empty" style="width: 100%;"></div></div>'
        win_w = min(100.0, max(0.0, wr))
        loss_w = 100.0 - win_w
        win_cls = 'spread' if is_spread else 'ou'
        win_html = f'<div class="daily-prog-seg {win_cls}" style="width: {win_w:.1f}%;"></div>' if win_w > 0 else ''
        loss_html = f'<div class="daily-prog-seg loss" style="width: {loss_w:.1f}%;"></div>' if loss_w > 0 else ''
        return f'<div class="daily-prog-bar">{win_html}{loss_html}</div>'

    sp_bar_html = _render_bar(sp_wr, sp_bets, True)
    ou_bar_html = _render_bar(ou_wr, ou_bets, False)

    return f'''<div class="daily-recap-box">
  <div class="daily-recap-header">
    <div class="daily-recap-title-area">
      <div class="daily-recap-title">
        <span>📅 สรุปผลงานประจำวัน: <strong>{filter_date}</strong></span>
      </div>
      <div class="daily-recap-meta">
        <span class="daily-meta-chip">🏀 แข่งขัน {total_games} คู่</span>
        <span class="daily-meta-chip success">✅ จบแล้ว {graded_games} คู่</span>
        {pending_chip}
        <span class="daily-meta-chip">🎯 รวม {ov_bets} ไม้</span>
      </div>
    </div>
    <div class="daily-overall-chip {ov_cls}">
      <div class="daily-overall-left">
        <span class="daily-overall-label">ผลรวมทั้งวัน:</span>
        <span class="daily-overall-val">{ov_wins}W - {ov_losses}L{ov_push_str}</span>
      </div>
      <div class="daily-overall-right">
        <span class="daily-overall-metric"><strong>{ov_wr:.1f}%</strong> WR</span>
        <span class="daily-overall-divider">|</span>
        <span class="daily-overall-metric"><strong>{ov_units:+.2f}</strong> U</span>
        <span class="daily-overall-divider">|</span>
        <span class="daily-overall-metric"><strong>{ov_roi:+.1f}%</strong> ROI</span>
      </div>
    </div>
  </div>

  <div class="daily-recap-grid">
    <div class="daily-market-card spread">
      <div class="daily-market-header">
        <div class="daily-market-title">
          <span class="daily-market-badge spread">SPREAD</span>
          <span>⚖️ แต้มต่อ</span>
        </div>
        <div class="daily-wr-badge {sp_wr_cls}">
          <span>{sp_wr:.1f}% WR</span>
        </div>
      </div>
      <div class="daily-stat-row">
        <div class="daily-stat-main">
          <div class="daily-wl-text">
            <span class="wl-w">{sp_wins}W</span>
            <span class="wl-div">-</span>
            <span class="wl-l">{sp_losses}L</span>
            {sp_push_html}
          </div>
          <div class="daily-sub-text">รวม {sp_bets} ไม้{sp_strong_info}</div>
        </div>
        <div class="daily-unit-block {sp_u_cls}">
          <div class="daily-unit-val">{sp_units:+.2f} <span class="daily-unit-u">Units</span></div>
          <div class="daily-roi-val">{sp_roi:+.1f}% ROI</div>
        </div>
      </div>
      {sp_bar_html}
    </div>

    <div class="daily-market-card ou">
      <div class="daily-market-header">
        <div class="daily-market-title">
          <span class="daily-market-badge ou">O/U</span>
          <span>📊 สูง / ต่ำ (เฉพาะไม้เน้น)</span>
        </div>
        <div class="daily-wr-badge {ou_wr_cls}">
          <span>{ou_wr:.1f}% WR</span>
        </div>
      </div>
      <div class="daily-stat-row">
        <div class="daily-stat-main">
          <div class="daily-wl-text">
            <span class="wl-w">{ou_wins}W</span>
            <span class="wl-div">-</span>
            <span class="wl-l">{ou_losses}L</span>
            {ou_push_html}
          </div>
          <div class="daily-sub-text">รวม {ou_bets} ไม้{ou_strong_info}</div>
        </div>
        <div class="daily-unit-block {ou_u_cls}">
          <div class="daily-unit-val">{ou_units:+.2f} <span class="daily-unit-u">Units</span></div>
          <div class="daily-roi-val">{ou_roi:+.1f}% ROI</div>
        </div>
      </div>
      {ou_bar_html}
    </div>
  </div>
</div>'''


def render_track_record_tab():
    st.subheader("🏆 สถิติความแม่นยำและการตรวจสอบผลย้อนหลัง (Track Record)")
    st.caption("ระบบบันทึกเส้นราคา ณ เวลาส่งและคำทำนายก่อนเริ่มแข่งอัตโนมัติ พร้อมตรวจผลสกอร์จริงเมื่อจบการแข่งขัน (`WIN` / `LOSS` / `PUSH`)")

    # Sync button row
    c_btn1, c_btn2 = st.columns([3, 1])
    with c_btn1:
        st.caption("ℹ️ ระบบตรวจผลและบันทึกสถิติถูกจัดการโดย Background Alert Workflow อัตโนมัติทุกรอบการรัน")
    with c_btn2:
        btn_clicked = False
        try:
            btn_clicked = st.button("🔄 รีเฟรชข้อมูลสถิติ", width="stretch", key="btn_sync_ledger")
        except Exception:
            btn_clicked = st.button("🔄 รีเฟรชข้อมูลสถิติ", key="btn_sync_ledger")
        if btn_clicked:
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    raw_ledger = load_ledger()
    if raw_ledger.empty:
        st.info("ยังไม่มีข้อมูลบันทึกคำทำนายในระบบ (ระบบจะบันทึกอัตโนมัติก่อนเริ่มแข่ง 15 นาที)")
        return

    ledger_df = ensure_published_columns(raw_ledger, derive=True)
    if 'model_version' in ledger_df.columns:
        v3_mask = ledger_df['model_version'].astype(str) == MODEL_VERSION
    else:
        v3_mask = pd.Series(False, index=ledger_df.index)
    v3_df = ledger_df[v3_mask]
    legacy_df = ledger_df[~v3_mask]

    # Spread follows Policy B (clash warns, never blocks); O/U sends STRONG only
    # and keeps LEAN as shadow. Let the user slice published vs raw and clash.
    stat_source = st.radio(
        "📚 แหล่งข้อมูลสถิติ",
        options=["published", "raw"],
        format_func=lambda v: {
            "published": "ไม้ที่ส่งจริง (Published)",
            "raw": "โมเดลดิบทั้งหมด (Raw model)"
        }[v],
        horizontal=True,
        index=0,
        key="track_stat_source",
    )
    clash_view = st.radio(
        "🎯 มุมมองตลาด",
        options=["all", "exclude", "only"],
        format_func=lambda v: {
            "all": "ทั้งหมด (All)",
            "exclude": "ตัดไม้ที่ตลาดสวนทาง (Non-clash)",
            "only": "เฉพาะไม้ที่ตลาดสวนทาง (Clash)"
        }[v],
        horizontal=True,
        index=0,
        key="track_clash_view",
    )

    # Headline stats: current model version, selected source + clash slice
    stats = safe_calculate_track_record(
        v3_df,
        published_only=(stat_source == "published"),
        clash_filter=clash_view
    )

    # Main KPI Cards: flat -110 baseline stays the full-sample headline;
    # real-odds ROI sits beside it with its coverage so a small subset is
    # never mistaken for the whole record.
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        wr = stats['overall']['win_rate']
        st.metric(
            label=f"🎯 Win Rate ({MODEL_VERSION})",
            value=f"{wr:.1f}%",
            delta=f"{stats['overall']['wins']}W - {stats['overall']['losses']}L ({stats['overall']['bets']} บิล)"
        )
    with col2:
        swr = stats['strong']['win_rate']
        st.metric(
            label="🔥 ไม้เน้น (Strong Picks)",
            value=f"{swr:.1f}%",
            delta=f"{stats['strong']['wins']}W - {stats['strong']['losses']}L ({stats['strong']['bets']} บิล)"
        )
    with col3:
        ou_wr = stats['strong_ou']['win_rate']
        sp_wr = stats['spread']['win_rate']
        st.metric(
            label="⚖️ Strong O/U vs แต้มต่อ",
            value=f"{ou_wr:.0f}% / {sp_wr:.0f}%",
            delta=f"สูง-ต่ำ(เน้น) {stats['strong_ou']['wins']}W | แต้มต่อ {stats['spread']['wins']}W"
        )
    ov_stats = stats['overall']
    with col4:
        flat_roi = ov_stats.get('roi_pct', 0.0)
        st.metric(
            label="💰 ผลตอบแทน (Flat -110)",
            value=f"{flat_roi:+.1f}%",
            delta=f"{ov_stats.get('net_units', 0.0):+.2f} Units",
            delta_color="normal" if flat_roi >= 0 else "inverse"
        )
    with col5:
        odds_bets = ov_stats.get('odds_bets', 0)
        coverage = ov_stats.get('odds_coverage_pct', 0.0)
        real_roi = ov_stats.get('roi_pct_real', 0.0)
        st.metric(
            label="🎟️ ผลตอบแทนตามราคาจริง",
            value=f"{real_roi:+.1f}%" if odds_bets else "—",
            delta=(
                f"{ov_stats.get('net_units_real', 0.0):+.2f} Units • {coverage:.0f}% coverage"
                if odds_bets else "ยังไม่มีข้อมูลราคา"
            ),
            delta_color="normal" if real_roi >= 0 else "inverse"
        )

    source_label = "ไม้ที่ส่งจริงสู่ผู้ใช้ (Published)" if stat_source == "published" else "โมเดลดิบทั้งหมด (Raw model)"
    st.warning(
        f"⚠️ **สถิติ {MODEL_VERSION} • {source_label} • n = {stats['overall']['bets']} ไม้** "
        f"— Spread ยังใช้ Policy B (ส่งทุก STRONG/LEAN) • O/U ส่งเฉพาะ STRONG "
        f"(ไม้เน้นสูงต่ำ) ส่วน LEAN เก็บเป็น shadow • clash เป็นเพียงป้ายเตือน "
        f"สลับ All / Non-clash / Clash ด้านบนได้"
    )

    st.caption(
        f"Flat -110 baseline: {ov_stats.get('roi_pct', 0.0):+.1f}% "
        f"({ov_stats.get('net_units', 0.0):+.2f} Units) • "
        f"Real-odds coverage: {ov_stats.get('odds_coverage_pct', 0.0):.0f}% "
        f"({ov_stats.get('odds_bets', 0)}/{ov_stats.get('bets', 0)} ไม้)"
    )
    if ov_stats.get('odds_bets', 0) > 0 and ov_stats.get('odds_coverage_pct', 0.0) < 50.0:
        st.caption(
            "⚠️ Real-odds coverage ต่ำกว่า 50% — ตัวเลขราคาจริงคิดจาก subset "
            "อาจยังไม่เป็นตัวแทนของทั้งชุด"
        )

    st.markdown("---")

    # Detailed Category Breakdown in expander (2 rows: Strong vs Lean + Verdict summary)
    with st.expander(f"📊 ดูรายละเอียดแยกตามหมวดหมู่ ({MODEL_VERSION} • {source_label})", expanded=True):
        st.caption("ตัวเลขในหมวดย่อยเป็น Flat -110 baseline • ตัวเลขราคาจริงและ coverage อยู่ที่การ์ดด้านบน")
        st.markdown("#### 🔥 ไม้เน้น (Strong Picks - โมเดลมั่นใจสูง)")
        b_r1_c1, b_r1_c2 = st.columns(2)
        with b_r1_c1:
            st.markdown("##### 🛡️ มั่นใจแต้มต่อ (Strong Spread)")
            s_sp = stats.get('strong_spread', {})
            st.write(f"- ชนะ/แพ้: **{s_sp.get('wins', 0)}W - {s_sp.get('losses', 0)}L - {s_sp.get('pushes', 0)}P**")
            st.write(f"- Win Rate: **{s_sp.get('win_rate', 0.0):.1f}%**")
            st.write(f"- กำไร/ขาดทุน: **{s_sp.get('net_units', 0.0):+.2f} Units** (`{s_sp.get('roi_pct', 0.0):+.1f}% ROI`)")
        with b_r1_c2:
            st.markdown("##### 🏀 มั่นใจสูง/ต่ำ (Strong O/U)")
            s_ou = stats.get('strong_ou', {})
            st.write(f"- ชนะ/แพ้: **{s_ou.get('wins', 0)}W - {s_ou.get('losses', 0)}L - {s_ou.get('pushes', 0)}P**")
            st.write(f"- Win Rate: **{s_ou.get('win_rate', 0.0):.1f}%**")
            st.write(f"- กำไร/ขาดทุน: **{s_ou.get('net_units', 0.0):+.2f} Units** (`{s_ou.get('roi_pct', 0.0):+.1f}% ROI`)")

        st.markdown("---")
        st.markdown("#### 📈 ไม้น่าสนใจแต้มต่อ (Lean Spread - สัญญาณน่าจับตา)")
        l_sp = stats.get('lean_spread', {})
        st.write(f"- ชนะ/แพ้: **{l_sp.get('wins', 0)}W - {l_sp.get('losses', 0)}L - {l_sp.get('pushes', 0)}P**")
        st.write(f"- Win Rate: **{l_sp.get('win_rate', 0.0):.1f}%**")
        st.write(f"- กำไร/ขาดทุน: **{l_sp.get('net_units', 0.0):+.2f} Units** (`{l_sp.get('roi_pct', 0.0):+.1f}% ROI`)")
        st.caption("หมายเหตุ: O/U แสดงเฉพาะไม้เน้น (STRONG) — ไม้ LEAN O/U ถูกเก็บเป็น shadow ไม่นับในสถิติที่ส่งจริง")

        st.markdown("---")
        vd = stats.get('verdict', {})
        st.caption(
            f"🌊 **สรุปฟันธงกระแสเงิน (Verdict Summary):** ชนะ/แพ้ **{vd.get('wins', 0)}W - {vd.get('losses', 0)}L - {vd.get('pushes', 0)}P** "
            f"| Win Rate **{vd.get('win_rate', 0.0):.1f}%** | กำไร/ขาดทุน **{vd.get('net_units', 0.0):+.2f} Units** (`{vd.get('roi_pct', 0.0):+.1f}% ROI`)"
        )

    # Legacy & Research Archive Expander
    if not legacy_df.empty:
        with st.expander("📜 ข้อมูลสถิติโมเดลรุ่นเก่า (v2 Legacy & Research Archive)", expanded=False):
            st.caption(
                "ℹ️ สถิติด้านล่างนี้เป็นบันทึกคำทำนายของโมเดลรุ่นเก่า (v2) ในอดีต (คำนวณจาก Raw Model ทั้งหมด ไม่ได้ผ่านการคัดกรองเฉพาะไม้ที่ส่งจริงสู่ผู้ใช้ จึงแยกไว้สำหรับอ้างอิงงานวิจัยเท่านั้น)"
            )
            leg_stats = safe_calculate_track_record(legacy_df, published_only=False)
            leg_col1, leg_col2, leg_col3, leg_col4 = st.columns(4)
            with leg_col1:
                leg_wr = leg_stats['overall']['win_rate']
                st.metric(
                    label="v2 Overall Win Rate",
                    value=f"{leg_wr:.1f}%",
                    delta=f"{leg_stats['overall']['wins']}W - {leg_stats['overall']['losses']}L ({leg_stats['overall']['bets']} บิล)"
                )
            with leg_col2:
                leg_swr = leg_stats['strong']['win_rate']
                st.metric(
                    label="v2 ไม้เน้น (Strong)",
                    value=f"{leg_swr:.1f}%",
                    delta=f"{leg_stats['strong']['wins']}W - {leg_stats['strong']['losses']}L ({leg_stats['strong']['bets']} บิล)"
                )
            with leg_col3:
                st.metric(
                    label="v2 O/U vs แต้มต่อ",
                    value=f"{leg_stats['over_under']['win_rate']:.0f}% / {leg_stats['spread']['win_rate']:.0f}%",
                    delta=f"สูง-ต่ำ {leg_stats['over_under']['wins']}W | แต้มต่อ {leg_stats['spread']['wins']}W"
                )
            with leg_col4:
                st.metric(
                    label="v2 ผลตอบแทน (ROI)",
                    value=f"{leg_stats['overall']['roi_pct']:+.1f}%",
                    delta=f"{leg_stats['overall']['net_units']:+.2f} Units",
                    delta_color="normal" if leg_stats['overall']['roi_pct'] >= 0 else "inverse"
                )

    st.markdown("### 📋 ตารางประวัติคำทำนายย้อนหลัง")

    # Available dates for date filtering
    avail_dates = get_available_ledger_dates(ledger_df)

    # 3 Filter controls
    f_c1, f_c2, f_c3 = st.columns([1.5, 1.2, 2.0])
    with f_c1:
        date_options = ["ทั้งหมด (All Dates)"] + avail_dates
        filter_date = st.selectbox("📅 เลือกวันที่", date_options)
    with f_c2:
        filter_status = st.selectbox("สถานะการแข่งขัน", ["ทั้งหมด", "ตรวจผลแล้ว (GRADED)", "รอผล (PENDING)"])
    with f_c3:
        filter_tier = st.selectbox(
            "ระดับความมั่นใจและประเภทไม้",
            [
                "ทั้งหมด",
                "🔥 มั่นใจแต้มต่อ (Strong Spread)",
                "🔥 มั่นใจสูงต่ำ (Strong O/U)",
                "✈️ น่าสนใจแต้มต่อ (Lean Spread)",
                "📈 น่าสนใจสูงต่ำ (Lean O/U)",
                "เฉพาะไม้เน้นทั้งหมด (Strong All)"
            ]
        )

    # Daily performance recap banner when a specific date is selected (Spread & O/U separated)
    if filter_date != "ทั้งหมด (All Dates)":
        daily_ledger = v3_df[v3_df['date'] == filter_date]
        d_stats = safe_calculate_track_record(
            daily_ledger,
            published_only=(stat_source == "published"),
            clash_filter=clash_view
        )
        render_html(_render_daily_recap_card(filter_date, daily_ledger, d_stats))

    filtered_df = ledger_df.copy()
    if filter_date != "ทั้งหมด (All Dates)":
        filtered_df = filtered_df[filtered_df['date'] == filter_date]

    if filter_status == "ตรวจผลแล้ว (GRADED)":
        filtered_df = filtered_df[filtered_df['status'] == 'GRADED']
    elif filter_status == "รอผล (PENDING)":
        filtered_df = filtered_df[filtered_df['status'] == 'PENDING']

    # Tier filters follow the published recommendation for current rows (what
    # users actually saw) and fall back to the raw model rec for legacy rows.
    def _display_rec(frame, prefix):
        pub = frame[f'{prefix}_published_recommendation'].astype(object)
        raw = frame[f'{prefix}_recommendation'].astype(object)
        is_v3_row = frame['model_version'].astype(str) == MODEL_VERSION if 'model_version' in frame.columns else pd.Series(False, index=frame.index)
        use_pub = is_v3_row & pub.notna()
        return pub.where(use_pub, raw).fillna('').astype(str)

    sp_display = _display_rec(filtered_df, 'sp')
    ou_display = _display_rec(filtered_df, 'ou')

    if filter_tier == "🔥 มั่นใจแต้มต่อ (Strong Spread)":
        filtered_df = filtered_df[sp_display.str.contains('STRONG', na=False)]
    elif filter_tier == "🔥 มั่นใจสูงต่ำ (Strong O/U)":
        filtered_df = filtered_df[ou_display.str.contains('STRONG', na=False)]
    elif filter_tier == "✈️ น่าสนใจแต้มต่อ (Lean Spread)":
        filtered_df = filtered_df[sp_display.str.contains('LEAN', na=False)]
    elif filter_tier == "📈 น่าสนใจสูงต่ำ (Lean O/U)":
        filtered_df = filtered_df[ou_display.str.contains('LEAN', na=False)]
    elif filter_tier == "เฉพาะไม้เน้นทั้งหมด (Strong All)":
        filtered_df = filtered_df[
            ou_display.str.contains('STRONG', na=False) |
            sp_display.str.contains('STRONG', na=False)
        ]

    # Helper badge formatter
    def format_badge(res):
        if pd.isna(res) or res is None or str(res).strip() == '':
            return "⏳ รอผล"
        r = str(res).upper().strip()
        if r == 'WIN': return "🟢 WIN"
        if r == 'LOSS': return "🔴 LOSS"
        if r == 'PUSH': return "🟡 PUSH"
        if r == 'SKIPPED': return "⚪ ข้าม"
        return str(res)

    def t_verdict(v):
        mapping = {
            'FOLLOW_MARKET': '🌊 ตามกระแสเงินตลาด',
            'FOLLOW_MODEL': '🛡️ ยึดโมเดลสถิติ',
            'CONFIRMED_ALIGNED': '🔥 สถิติ & ตลาดตรงกัน',
            'MOVE_ALIGNED': '🔥 ตลาดหนุน (Confirmed)',
            'STABLE_MODEL': '➖ ตลาดนิ่ง (Confirmed)',
            'MOVE_CONFLICT': '⚠️ ตลาดสวนทาง (Conflict)',
            'CAPITAL_PRESERVATION': '🛡️ รักษาเงินทุน (Pass)',
            'PASS': '⚖️ ข้าม (Pass)',
            'NEUTRAL_WATCH': '⚖️ รอดูสถานการณ์',
        }
        val = str(v).strip()
        if not val or val == 'None' or val == 'nan':
            return '-'
        return mapping.get(val, val)

    def format_score(row):
        if pd.notna(row.get('home_score')) and pd.notna(row.get('away_score')):
            try:
                return f"{int(row['away_score'])} - {int(row['home_score'])}"
            except Exception:
                return f"{row['away_score']} - {row['home_score']}"
        return "⏳ รอแข่ง/ยังไม่จบ"

    display_rows = []
    for _, row in filtered_df.iterrows():
        is_v3 = row.get('model_version') == MODEL_VERSION
        if is_v3:
            ou_rec = row.get('ou_published_recommendation') or row.get('ou_recommendation') or 'NEUTRAL'
            sp_rec = row.get('sp_published_recommendation') or row.get('sp_recommendation') or 'NEUTRAL'
            ou_res_val = row.get('ou_published_result') if pd.notna(row.get('ou_published_result')) else row.get('ou_result')
            sp_res_val = row.get('sp_published_result') if pd.notna(row.get('sp_published_result')) else row.get('sp_result')
        else:
            ou_rec = str(row.get('ou_recommendation', ''))
            sp_rec = str(row.get('sp_recommendation', ''))
            ou_res_val = row.get('ou_result')
            sp_res_val = row.get('sp_result')

        ou_line = f"O/U {row.get('total_line')}" if pd.notna(row.get('total_line')) else "-"
        sp_line = f"{row.get('spread_line'):+g}" if pd.notna(row.get('spread_line')) else "-"

        clash_bits = []
        if str(row.get('sp_clash_flag', '')).strip().lower() in ('true', '1', '1.0'):
            clash_bits.append('SP')
        if str(row.get('ou_clash_flag', '')).strip().lower() in ('true', '1', '1.0'):
            clash_bits.append('O/U')
        clash_text = f"⚠️ {', '.join(clash_bits)} สวนทาง" if clash_bits else "-"

        display_rows.append({
            "วันที่": row.get('date', '-'),
            "คู่แข่งขัน": f"{row.get('away_team', '')} @ {row.get('home_team', '')}",
            "สกอร์จริง": format_score(row),
            "เส้น ณ เวลาส่ง": f"{ou_line} | ต่อ {sp_line}",
            "คำทำนาย สูง/ต่ำ": f"{t_rec(ou_rec)} [{format_badge(ou_res_val)}]",
            "กระแสเงิน O/U": t_verdict(row.get('ou_verdict')),
            "คำทำนาย แต้มต่อ": f"{t_rec(sp_rec, spread_line=row.get('spread_line'))} [{format_badge(sp_res_val)}]",
            "กระแสเงิน แต้มต่อ": t_verdict(row.get('sp_verdict')),
            "Clash": clash_text,
            "เวอร์ชัน": str(row.get('model_version', 'v2')),
            "สถานะ": "✅ จบแล้ว" if row.get('status') == 'GRADED' else "⏳ รอผล"
        })

    if display_rows:
        table_df = pd.DataFrame(display_rows)
        st.dataframe(table_df, hide_index=True)
    else:
        st.info("ไม่พบรายการที่ตรงกับเงื่อนไขการค้นหา")

    # CSV Download
    csv_bytes = ledger_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 ดาวน์โหลดไฟล์ประวัติคำทำนาย (CSV)",
        data=csv_bytes,
        file_name="nba_predictions_ledger.csv",
        mime="text/csv"
    )

    # Excel Download: one workbook split into legacy / current / current O-U LEAN sheets.
    try:
        from analysis.ledger_export import build_ledger_workbook
        xlsx_bytes = build_ledger_workbook(ledger_df)
        st.download_button(
            label=f"📥 ดาวน์โหลด Excel (Legacy / {MODEL_VERSION} / O/U LEAN)",
            data=xlsx_bytes,
            file_name=f"nba_ledger_{datetime.now(THAI_TZ).strftime('%Y-%m-%d')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_ledger_xlsx",
        )
    except Exception as exc:
        st.caption(f"⚠️ สร้างไฟล์ Excel ไม่สำเร็จ: {exc}")


tab_live, tab_track = st.tabs(["🏀 วิเคราะห์สด (Live)", "🏆 สถิติย้อนหลัง (Track)"])

with tab_live:
    render_game_slate(selected_date, should_auto_refresh)

with tab_track:
    render_track_record_tab()
