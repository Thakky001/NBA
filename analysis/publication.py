"""Central publication gate.

Separates two questions that used to be conflated in the ledger:

1. What does the model think?  (``*_recommendation`` - raw, kept for research)
2. What did we actually send to users?  (published fields - used for display,
   grading and public statistics)

Policy (B): every STRONG/LEAN recommendation is published, even when the
line-movement verdict conflicts with the model. A clash is recorded as a
warning flag so statistics can be sliced afterwards (all / non-clash / clash).
NEUTRAL recommendations are not picks and are never published.

``block_on_clash=True`` reproduces the legacy gate that was in force before
this policy change. It is used only to reconstruct what historical rows were
actually sent, never for new alerts.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

#: Line-movement verdicts that used to block a pick (legacy) and now only warn.
CLASH_VERDICTS = frozenset({'CAPITAL_PRESERVATION', 'PASS', 'MOVE_CONFLICT'})

#: O/U publication policy. O/U CLV is not positive and LEAN is a net loser, so
#: the default sends only STRONG totals; LEAN totals keep being recorded and
#: graded for shadow CLV but are never sent. ``off`` publishes no total at all;
#: ``all`` restores Policy B (both STRONG and LEAN).
OU_PUBLISH_MODES = ('all', 'strong_only', 'off')
DEFAULT_OU_PUBLISH_MODE = 'strong_only'


def ou_publish_mode() -> str:
    """Return the configured O/U publication mode (default ``strong_only``)."""
    raw = str(os.environ.get('OU_PUBLISH_MODE', DEFAULT_OU_PUBLISH_MODE)).strip().lower()
    return raw if raw in OU_PUBLISH_MODES else DEFAULT_OU_PUBLISH_MODE

_PICK_WORDS = ('STRONG', 'LEAN')
_BLANK_TOKENS = {'', 'nan', 'none', 'nat', '<na>'}


def _text(value: Any) -> str:
    """Return a trimmed string, mapping pandas-style nulls to ''."""
    if value is None:
        return ''
    text = str(value).strip()
    return '' if text.lower() in _BLANK_TOKENS else text


def is_pick_recommendation(recommendation: Any) -> bool:
    """True when a recommendation asks for a side (STRONG/LEAN ...)."""
    upper = _text(recommendation).upper()
    return any(word in upper for word in _PICK_WORDS)


def market_verdict(market_res: Optional[Dict[str, Any]]) -> Optional[str]:
    """Extract the line-movement verdict from a market result."""
    if not market_res:
        return None
    line_movement = market_res.get('line_movement') or {}
    return _text(line_movement.get('verdict')) or None


def analysis_global_clash(analysis: Optional[Dict[str, Any]]) -> bool:
    """True when the whole analysis is flagged as a market clash."""
    if not analysis:
        return False
    if analysis.get('is_market_clash') is True:
        return True
    line_movement = analysis.get('line_movement') or {}
    return _text(line_movement.get('verdict')).upper() in CLASH_VERDICTS


def _shadow(reason: str, rec: str, clash: bool, verdict: Optional[str]) -> Dict[str, Any]:
    """A pick that is tracked but deliberately not published."""
    return {
        'is_published': False,
        'published_recommendation': 'NEUTRAL',
        'publish_reason': reason,
        'clash': clash,
        'verdict': verdict,
        'model_recommendation': rec,
        'is_market_clash': clash,
    }


def resolve_market(
    market_res: Optional[Dict[str, Any]],
    global_clash: bool = False,
    verdict: Optional[str] = None,
    block_on_clash: bool = False,
    require_strong: bool = False,
    enabled: bool = True
) -> Dict[str, Any]:
    """Decide whether one market pick was published.

    Returns a dict with:
        is_published: bool
        published_recommendation: recommendation users saw ('PASS' only when a
            legacy gate blocked the pick, 'NEUTRAL' when the model had no pick)
        publish_reason: None when published, otherwise a stable reason code
        clash: bool - the market conflicts with line movement (warning label)
        verdict: the line-movement verdict used for the decision
        model_recommendation: the raw model recommendation
        is_market_clash: alias of ``clash``
    """
    market_res = market_res or {}
    rec = _text(market_res.get('recommendation')) or 'NEUTRAL'
    v = _text(verdict) or market_verdict(market_res) or ''
    verdict_upper = v.upper()
    clash = bool(
        global_clash
        or market_res.get('is_market_clash') is True
        or verdict_upper in CLASH_VERDICTS
    )

    if not is_pick_recommendation(rec):
        return {
            'is_published': False,
            'published_recommendation': 'NEUTRAL',
            'publish_reason': 'NEUTRAL',
            'clash': clash,
            'verdict': v or None,
            'model_recommendation': rec,
            'is_market_clash': clash,
        }

    if not enabled:
        return _shadow('MARKET_PUBLISH_DISABLED', rec, clash, v or None)
    if require_strong and 'LEAN' in rec.upper():
        return _shadow('LEAN_SHADOW_ONLY', rec, clash, v or None)

    if clash and block_on_clash:
        return {
            'is_published': False,
            'published_recommendation': 'PASS',
            'publish_reason': f'MARKET_CLASH_{verdict_upper or "CONFLICT"}',
            'clash': True,
            'verdict': v or None,
            'model_recommendation': rec,
            'is_market_clash': True,
        }

    return {
        'is_published': True,
        'published_recommendation': rec,
        'publish_reason': None,
        'clash': clash,
        'verdict': v or None,
        'model_recommendation': rec,
        'is_market_clash': clash,
    }


def resolve_analysis(
    analysis: Optional[Dict[str, Any]],
    block_on_clash: bool = False,
    ou_mode: Optional[str] = None
) -> Dict[str, Any]:
    """Resolve publication for both markets of an analysis object.

    ``ou_mode`` overrides the configured O/U policy for one call. Spread keeps
    Policy B in every mode; only the total market is affected.
    """
    analysis = analysis or {}
    mode = (ou_mode or ou_publish_mode()).strip().lower()
    if mode not in OU_PUBLISH_MODES:
        mode = DEFAULT_OU_PUBLISH_MODE
    global_clash = analysis_global_clash(analysis)
    return {
        'global_clash': global_clash,
        'spread': resolve_market(analysis.get('spread') or {}, global_clash, block_on_clash=block_on_clash),
        'over_under': resolve_market(
            analysis.get('over_under') or {},
            global_clash,
            block_on_clash=block_on_clash,
            require_strong=(mode == 'strong_only'),
            enabled=(mode != 'off'),
        ),
    }


def resolve_row(row: Any, prefix: str, block_on_clash: bool = False) -> Dict[str, Any]:
    """Derive publication fields from an existing ledger row.

    Derivation follows Policy B by default. Pass ``block_on_clash=True`` only
    to reconstruct the old gate (used by regression tests).
    """
    rec = _text(row.get(f'{prefix}_recommendation')) or 'NEUTRAL'
    verdict = _text(row.get(f'{prefix}_verdict'))
    return resolve_market(
        {'recommendation': rec},
        global_clash=verdict.upper() in CLASH_VERDICTS,
        verdict=verdict or None,
        block_on_clash=block_on_clash,
    )
