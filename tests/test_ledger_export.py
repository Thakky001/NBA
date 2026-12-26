"""Tests for the multi-sheet Excel ledger export."""

import io
import unittest

import pandas as pd
from openpyxl import load_workbook

from analysis.ledger_export import (
    SHEET_LEAN,
    SHEET_SUMMARY,
    SHEET_V2,
    SHEET_V3,
    build_ledger_workbook,
    split_ledger,
)
from analysis.prediction_tracker import MODEL_VERSION


def _frame():
    return pd.DataFrame([
        {
            'game_id': 'v2-1', 'date': '2026-11-01', 'model_version': 'nba-baseline-v2',
            'status': 'GRADED', 'sp_result': 'WIN', 'ou_result': 'LOSS',
            'sp_recommendation': 'STRONG HOME', 'ou_recommendation': 'STRONG OVER',
        },
        {
            'game_id': 'v3-legacy', 'date': '2026-11-19', 'model_version': 'nba-baseline-v3',
            'status': 'GRADED', 'sp_result': 'LOSS', 'ou_result': 'WIN',
            'sp_recommendation': 'STRONG AWAY', 'ou_recommendation': 'LEAN UNDER',
        },
        {
            'game_id': 'v4-1', 'date': '2026-11-20', 'model_version': MODEL_VERSION,
            'status': 'GRADED', 'sp_result': 'LOSS', 'ou_result': 'WIN',
            'sp_recommendation': 'LEAN AWAY', 'ou_recommendation': 'STRONG UNDER',
        },
        {
            'game_id': 'v4-2', 'date': '2026-11-21', 'model_version': MODEL_VERSION,
            'status': 'GRADED', 'sp_result': 'WIN', 'ou_result': 'LOSS',
            'sp_recommendation': 'STRONG HOME', 'ou_recommendation': 'LEAN OVER',
        },
        {
            'game_id': 'blank-1', 'date': '2026-10-21', 'model_version': None,
            'status': 'GRADED', 'sp_result': 'WIN', 'ou_result': 'WIN',
            'sp_recommendation': 'STRONG HOME', 'ou_recommendation': 'NEUTRAL',
        },
    ])


class TestSplitLedger(unittest.TestCase):
    def test_splits_legacy_current_and_lean(self):
        legacy, current, lean = split_ledger(_frame())
        self.assertEqual(len(legacy), 3)   # v2 + superseded v3 + blank model_version
        self.assertEqual(len(current), 2)
        self.assertEqual(list(lean['game_id']), ['v4-2'])

    def test_input_is_not_mutated(self):
        frame = _frame()
        before = frame.copy(deep=True)
        split_ledger(frame)
        pd.testing.assert_frame_equal(frame, before)

    def test_empty_input(self):
        v2, v3, lean = split_ledger(None)
        self.assertTrue(v2.empty and v3.empty and lean.empty)


class TestWorkbook(unittest.TestCase):
    def _load(self, data):
        return load_workbook(io.BytesIO(data), read_only=True)

    def test_sheets_and_row_counts(self):
        wb = self._load(build_ledger_workbook(_frame()))
        self.assertEqual(
            wb.sheetnames,
            [SHEET_SUMMARY, SHEET_V2, SHEET_V3, SHEET_LEAN],
        )
        # max_row includes the header row.
        self.assertEqual(wb[SHEET_V2].max_row, 4)
        self.assertEqual(wb[SHEET_V3].max_row, 3)
        self.assertEqual(wb[SHEET_LEAN].max_row, 2)

    def test_features_snapshot_is_not_exported(self):
        frame = _frame()
        frame['features_snapshot'] = ['{"big": "json"}'] * len(frame)
        wb = self._load(build_ledger_workbook(frame))
        headers = [c.value for c in next(wb[SHEET_V3].iter_rows(max_row=1))]
        self.assertNotIn('features_snapshot', headers)
        self.assertIn('ou_recommendation', headers)

    def test_empty_ledger_still_builds(self):
        data = build_ledger_workbook(pd.DataFrame())
        wb = self._load(data)
        self.assertEqual(
            wb.sheetnames,
            [SHEET_SUMMARY, SHEET_V2, SHEET_V3, SHEET_LEAN],
        )


if __name__ == '__main__':
    unittest.main()
