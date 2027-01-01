"""Regression tests ensuring unit tests never execute the Streamlit app."""

import ast
import hashlib
import importlib
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import app_helpers


def _file_digest(path):
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


class TestAppImportIsolation(unittest.TestCase):

    def test_tests_do_not_import_streamlit_app(self):
        """Importing ``app`` runs Streamlit startup and fetches real injuries."""
        tests_dir = os.path.dirname(os.path.abspath(__file__))
        offenders = []
        for fname in os.listdir(tests_dir):
            if not fname.endswith('.py') or fname == os.path.basename(__file__):
                continue
            path = os.path.join(tests_dir, fname)
            with open(path, 'r', encoding='utf-8-sig') as fh:
                tree = ast.parse(fh.read(), filename=path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    if any(alias.name == 'app' for alias in node.names):
                        offenders.append((fname, node.lineno))
                elif isinstance(node, ast.ImportFrom):
                    if node.module == 'app':
                        offenders.append((fname, node.lineno))
        self.assertEqual(offenders, [], f"Tests must not import app: {offenders}")

    def test_importing_helpers_does_not_fetch_or_write_injuries(self):
        """Helper imports stay pure: no network call and no cache write."""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        injuries_path = os.path.join(root, 'data', 'raw', 'espn_injuries.csv')
        before_digest = _file_digest(injuries_path)
        before_mtime = os.path.getmtime(injuries_path) if os.path.exists(injuries_path) else None

        with patch(
            'collectors.espn_collector.ESPNCollector.get_injuries',
            side_effect=AssertionError('helper import must not fetch injuries'),
        ):
            importlib.reload(app_helpers)

        self.assertEqual(_file_digest(injuries_path), before_digest)
        if before_mtime is not None:
            self.assertEqual(os.path.getmtime(injuries_path), before_mtime)

    def test_format_and_sort_starters_does_not_call_injuries(self):
        with patch(
            'collectors.espn_collector.ESPNCollector.get_injuries',
            side_effect=AssertionError('formatting starters must not fetch injuries'),
        ):
            result = app_helpers.format_and_sort_starters(
                [{'name': 'Stephen Curry', 'position': 'PG'}],
                {'stephen curry': 'PG'},
                {'stephen curry': {'pts': 26.6, 'reb': 4.5, 'ast': 5.1, 'eff': 24.2}},
                {},
            )
        self.assertEqual(result[0]['status_code'], 'OK')

    def test_app_reloads_stale_app_helpers_after_deploy(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, 'app.py'), 'r', encoding='utf-8') as fh:
            content = fh.read()
        self.assertIn("sys.modules.pop('app_helpers', None)", content)
        self.assertGreaterEqual(
            content.count('select_derived_team_profile'), 3
        )

    def test_fresh_interpreter_import_of_helpers_leaves_injuries_untouched(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        injuries_path = os.path.join(root, 'data', 'raw', 'espn_injuries.csv')
        before = _file_digest(injuries_path)
        proc = subprocess.run(
            [
                sys.executable, '-c',
                'from app_helpers import format_and_sort_starters, fetch_game_odds_compat',
            ],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(_file_digest(injuries_path), before)


if __name__ == '__main__':
    unittest.main()
