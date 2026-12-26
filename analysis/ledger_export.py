"""Excel export of the prediction ledger, split by model and O/U tier.

One workbook, several sheets:

    Summary                 - row counts per bucket
    v2_Legacy               - every row not produced by the current model
    <current-version>_All   - current model rows (for example v4_All)
    <current-version>_OU_LEAN - current O/U LEAN picks (shadow research, kept out of headline stats)

The web app serves this as a single download. Nothing here mutates the ledger;
callers pass the frame they already loaded.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from analysis.prediction_tracker import MODEL_VERSION

#: Columns kept in the download. Only those present in the frame are written.
#: Deliberately drops ``features_snapshot`` and the raw odds JSON blobs: they
#: are long strings that blow past Excel's cell limit and add no reading value.
EXPORT_COLUMNS: Sequence[str] = (
    "date", "game_id", "home_team", "away_team", "model_version", "status",
    "spread_line", "total_line", "actual_margin", "actual_total",
    "home_score", "away_score",
    "sp_recommendation", "sp_result",
    "sp_published_recommendation", "sp_published_result",
    "sp_verdict", "sp_clash_flag", "sp_is_published",
    "sp_cover_edge", "sp_win_prob",
    "ou_recommendation", "ou_result",
    "ou_published_recommendation", "ou_published_result",
    "ou_verdict", "ou_clash_flag", "ou_is_published", "ou_publish_reason",
    "ou_edge", "ou_win_prob",
    "projected_total", "projected_margin", "forecast_as_of", "graded_at",
)

# Rows from any version other than the current one are historical. Keeping this
# dynamic avoids pooling the old v3 ledger with the v4 cut-over (or writing
# current rows into the legacy sheet).
_MODEL_TAG = MODEL_VERSION.rsplit("-", 1)[-1]
SHEET_SUMMARY = "Summary"
SHEET_V2 = "v2_Legacy"
SHEET_V3 = f"{_MODEL_TAG}_All"
SHEET_LEAN = f"{_MODEL_TAG}_OU_LEAN"

RESULT_COLUMNS = (
    "sp_result", "sp_published_result", "ou_result", "ou_published_result",
)


def _present_columns(df: pd.DataFrame) -> List[str]:
    return [col for col in EXPORT_COLUMNS if col in df.columns]


def _v3_mask(df: pd.DataFrame) -> pd.Series:
    if "model_version" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["model_version"].astype(str) == MODEL_VERSION


def split_ledger(df: Optional[pd.DataFrame]):
    """Return ``(legacy, current, lean)`` frames without touching the input.

    ``legacy`` is everything that is not the current ``MODEL_VERSION``,
    including early rows with a blank ``model_version`` and superseded v3 rows.
    ``lean`` is current rows whose raw O/U recommendation contains LEAN (the
    shadow-only tier).
    """
    if df is None or df.empty:
        empty = df.iloc[0:0] if isinstance(df, pd.DataFrame) else pd.DataFrame()
        return empty, empty, empty

    v3_mask = _v3_mask(df)
    v3 = df[v3_mask]
    v2 = df[~v3_mask]

    if "ou_recommendation" in v3.columns:
        lean_mask = (
            v3["ou_recommendation"]
            .astype(str)
            .str.upper()
            .str.contains("LEAN", na=False)
        )
    else:
        lean_mask = pd.Series(False, index=v3.index)
    return v2, v3, v3[lean_mask]


def _summary_frame(v2: pd.DataFrame, v3: pd.DataFrame, lean: pd.DataFrame) -> pd.DataFrame:
    def _row(label: str, part: pd.DataFrame) -> Dict[str, Any]:
        rows = int(len(part))
        if rows and "status" in part.columns:
            graded = int((part["status"].astype(str).str.upper() == "GRADED").sum())
        else:
            graded = 0
        return {"bucket": label, "rows": rows, "graded": graded, "pending": rows - graded}

    return pd.DataFrame([
        _row(SHEET_V2, v2),
        _row(SHEET_V3, v3),
        _row(SHEET_LEAN, lean),
    ])


def _format_sheet(ws, n_rows: int, columns: Sequence[str]) -> None:
    """Freeze the header, add a filter, size columns and colour results."""
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    ws.freeze_panes = "A2"
    if columns:
        last = get_column_letter(len(columns))
        ws.auto_filter.ref = f"A1:{last}{max(1, n_rows + 1)}"

    header_fill = PatternFill("solid", fgColor="1F2937")
    header_font = Font(bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font

    for idx, name in enumerate(columns, start=1):
        width = len(str(name))
        if n_rows > 0:
            for value in ws.iter_cols(
                min_col=idx, max_col=idx, min_row=2, max_row=n_rows + 1, values_only=True
            ):
                for v in value:
                    if v is not None:
                        width = max(width, len(str(v)))
        ws.column_dimensions[get_column_letter(idx)].width = min(48, max(10, width + 2))

    if n_rows <= 0:
        return

    win = PatternFill("solid", fgColor="C6EFCE")
    loss = PatternFill("solid", fgColor="FFC7CE")
    push = PatternFill("solid", fgColor="FFEB9C")
    for name in RESULT_COLUMNS:
        if name not in columns:
            continue
        letter = get_column_letter(columns.index(name) + 1)
        rng = f"{letter}2:{letter}{n_rows + 1}"
        ws.conditional_formatting.add(
            rng, CellIsRule(operator="equal", formula=['"WIN"'], fill=win)
        )
        ws.conditional_formatting.add(
            rng, CellIsRule(operator="equal", formula=['"LOSS"'], fill=loss)
        )
        ws.conditional_formatting.add(
            rng, CellIsRule(operator="equal", formula=['"PUSH"'], fill=push)
        )


def build_ledger_workbook(df: Optional[pd.DataFrame] = None) -> bytes:
    """Build the multi-sheet ``.xlsx`` and return it as bytes.

    An empty or ``None`` ledger still produces a valid workbook with headers so
    the download button never fails.
    """
    frame = df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    v2, v3, lean = split_ledger(frame)
    columns = _present_columns(frame)
    summary = _summary_frame(v2, v3, lean)
    summary_columns = list(summary.columns)

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name=SHEET_SUMMARY, index=False)
        _format_sheet(writer.sheets[SHEET_SUMMARY], len(summary), summary_columns)

        for name, part in ((SHEET_V2, v2), (SHEET_V3, v3), (SHEET_LEAN, lean)):
            if columns:
                part.to_excel(writer, sheet_name=name, index=False, columns=columns)
            else:
                part.to_excel(writer, sheet_name=name, index=False)
            _format_sheet(writer.sheets[name], len(part), columns)

    return buffer.getvalue()
