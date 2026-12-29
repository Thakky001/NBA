"""Git merge driver for data/raw/cache_snapshot_meta.json.

Usage (configured via .gitattributes / merge.snapshot-meta.driver):
    python scripts/merge_snapshot_metadata.py BASE OURS THEIRS

Keeps the newest timestamp for every dataset and preserves keys added by
either side, then writes the merged JSON back to OURS.
"""

from __future__ import annotations

import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from processing.snapshot_metadata import merge_metadata_payloads  # noqa: E402


def _read_json(path: str):
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            return json.load(fh)
    except Exception:
        return {}


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:
        print(
            'usage: merge_snapshot_metadata.py BASE OURS THEIRS',
            file=sys.stderr,
        )
        return 2
    _base, ours, theirs = args
    merged = merge_metadata_payloads(
        _read_json(ours),
        _read_json(theirs),
    )
    tmp = ours + '.merge.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(merged, fh, indent=2, sort_keys=True)
        fh.write('\n')
    os.replace(tmp, ours)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
