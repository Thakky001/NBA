"""Backfill/migrate publication columns for the v3 ledger.

Policy B: every STRONG/LEAN pick is a real pick, even when line movement
clashes. Rows previously stored as ``PASS`` (the old clash gate) are therefore
rewritten to the actual recommendation and re-graded. NEUTRAL rows stay
unpublished because the model had no side. Raw columns are never modified.

Idempotent: rows already published are left as-is.

Usage:
    python scripts/backfill_published_ledger.py            # write
    python scripts/backfill_published_ledger.py --dry-run  # report only
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from analysis.prediction_tracker import (  # noqa: E402
    MODEL_VERSION,
    PUBLISHED_COLUMNS,
    _as_bool,
    _is_blank,
    ensure_published_columns,
    load_ledger,
    save_ledger,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill published columns for v3 ledger rows")
    parser.add_argument('--dry-run', action='store_true', help="Report changes without writing")
    args = parser.parse_args()

    ledger = load_ledger()
    if ledger.empty:
        print("Ledger is empty; nothing to backfill.")
        return 0

    if 'model_version' in ledger.columns:
        v3_mask = ledger['model_version'].astype(str) == MODEL_VERSION
    else:
        v3_mask = pd.Series(False, index=ledger.index)

    v3 = ledger[v3_mask].copy()
    if v3.empty:
        print(f"No {MODEL_VERSION} rows found; nothing to backfill.")
        return 0

    filled = ensure_published_columns(v3, derive=True)

    # Timestamp what was sent (best available evidence: forecast_as_of).
    for idx, row in filled.iterrows():
        published = _as_bool(row.get('sp_is_published')) or _as_bool(row.get('ou_is_published'))
        if published and _is_blank(row.get('published_at')):
            filled.at[idx, 'published_at'] = row.get('forecast_as_of')
        if _is_blank(row.get('record_source')):
            filled.at[idx, 'record_source'] = 'legacy'

    out = ledger.copy()
    for col in PUBLISHED_COLUMNS:
        if col in filled.columns:
            out.loc[filled.index, col] = filled[col]

    sp_pub = filled['sp_is_published'].map(lambda v: _as_bool(v))
    ou_pub = filled['ou_is_published'].map(lambda v: _as_bool(v))
    sp_clash = filled['sp_clash_flag'].map(lambda v: _as_bool(v))
    ou_clash = filled['ou_clash_flag'].map(lambda v: _as_bool(v))

    print(f"v3 rows: {len(filled)}")
    print(f"SP published: {int(sp_pub.sum())} | SP suppressed: {int((~sp_pub).sum())} | SP clash: {int(sp_clash.sum())}")
    print(f"OU published: {int(ou_pub.sum())} | OU suppressed: {int((~ou_pub).sum())} | OU clash: {int(ou_clash.sum())}")
    print(
        "SP published results: "
        f"{filled.loc[sp_pub, 'sp_published_result'].value_counts().to_dict()}"
    )
    print(
        "OU published results: "
        f"{filled.loc[ou_pub, 'ou_published_result'].value_counts().to_dict()}"
    )

    if args.dry_run:
        print("Dry run: no file written.")
        return 0

    save_ledger(out)
    print("Backfilled publication columns and saved ledger.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
