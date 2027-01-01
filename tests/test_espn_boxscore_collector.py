"""Tests for the incremental ESPN box-score backup collector."""

import copy
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import requests

from collectors.espn_boxscore_collector import ESPNBoxscoreCollector
from processing import snapshot_metadata
from processing.data_health import CACHE_MAX_AGE_HOURS


PLAYER_NAMES = [
    'MIN', 'PTS', 'FG', '3PT', 'FT', 'REB', 'AST',
    'TO', 'STL', 'BLK', 'OREB', 'DREB', 'PF', '+/-',
]


def _team_stats(turnovers='12', team_turnovers='2'):
    return [
        {'name': 'fieldGoalsMade-fieldGoalsAttempted', 'displayValue': '40-88'},
        {'name': 'threePointFieldGoalsMade-threePointFieldGoalsAttempted',
         'displayValue': '15-40'},
        {'name': 'freeThrowsMade-freeThrowsAttempted', 'displayValue': '15-20'},
        {'name': 'totalRebounds', 'displayValue': '45'},
        {'name': 'offensiveRebounds', 'displayValue': '10'},
        {'name': 'defensiveRebounds', 'displayValue': '35'},
        {'name': 'assists', 'displayValue': '25'},
        {'name': 'steals', 'displayValue': '8'},
        {'name': 'blocks', 'displayValue': '5'},
        {'name': 'turnovers', 'displayValue': turnovers},
        {'name': 'teamTurnovers', 'displayValue': team_turnovers},
        {'name': 'totalTurnovers', 'displayValue': str(
            int(turnovers) + int(team_turnovers)
        )},
        {'name': 'fouls', 'displayValue': '18'},
    ]


def _athlete(athlete_id, name, stats, did_not_play=False, active=True):
    return {
        'athlete': {'id': str(athlete_id), 'displayName': name},
        'didNotPlay': did_not_play,
        'active': active,
        'starter': False,
        'reason': "COACH'S DECISION",
        'stats': stats,
    }


def _make_payload(game_note=None):
    header = {
        'season': {'year': 2027, 'type': 2},
        'competitions': [{
            'status': {'period': None, 'type': {'name': 'STATUS_FINAL'}},
            'competitors': [
                {
                    'id': '1', 'homeAway': 'home', 'score': '110',
                    'linescores': [{}, {}, {}, {}],
                    'team': {'id': '1', 'displayName': 'Boston Celtics',
                             'abbreviation': 'BOS'},
                },
                {
                    'id': '2', 'homeAway': 'away', 'score': '100',
                    'linescores': [{}, {}, {}, {}, {}],
                    'team': {'id': '2', 'displayName': 'Miami Heat',
                             'abbreviation': 'MIA'},
                },
            ],
        }],
    }
    if game_note:
        header['gameNote'] = game_note
    return {
        'header': header,
        'boxscore': {
            'teams': [
                {
                    'team': {'id': '1', 'displayName': 'Boston Celtics',
                             'abbreviation': 'BOS'},
                    'statistics': _team_stats(),
                },
                {
                    'team': {'id': '2', 'displayName': 'Miami Heat',
                             'abbreviation': 'MIA'},
                    'statistics': _team_stats(turnovers='14', team_turnovers='1'),
                },
            ],
            'players': [
                {
                    'team': {'id': '1', 'displayName': 'Boston Celtics',
                             'abbreviation': 'BOS'},
                    'statistics': [{
                        'names': PLAYER_NAMES,
                        'athletes': [
                            _athlete(101, 'Jayson Tatum', [
                                '35:30', '30', '10-20', '4-8', '6-7', '8',
                                '5', '2', '1', '1', '1', '7', '2', '+10',
                            ]),
                            _athlete(102, 'DNP Guy', [
                                '--', '0', '0-0', '0-0', '0-0', '0', '0',
                                '0', '0', '0', '0', '0', '0', '0',
                            ], active=False),
                            _athlete(103, 'Zero Min Guy', [
                                '0', '0', '0-0', '0-0', '0-0', '0', '0',
                                '0', '0', '0', '0', '0', '0', '0',
                            ]),
                        ],
                    }],
                },
                {
                    'team': {'id': '2', 'displayName': 'Miami Heat',
                             'abbreviation': 'MIA'},
                    'statistics': [{
                        'names': PLAYER_NAMES,
                        'athletes': [
                            _athlete(201, 'Bam Adebayo', [
                                '30:00', '20', '8-15', '0-1', '4-5', '10',
                                '3', '1', '1', '2', '3', '7', '2', '-10',
                            ]),
                        ],
                    }],
                },
            ],
        },
    }


def _schedule(rows):
    return pd.DataFrame(rows, columns=['game_id', 'date', 'status', 'season_type'])


def _read_bytes(path):
    with open(path, 'rb') as fh:
        return fh.read()


class _FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(
                f'HTTP {self.status_code}', response=self
            )


class TestESPNBoxscoreCollector(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_parse_summary_team_and_player_rows(self):
        parsed = ESPNBoxscoreCollector.parse_summary(
            'g1', _make_payload(), '2026-12-31T00:00Z'
        )
        self.assertIsNotNone(parsed)
        self.assertEqual(len(parsed['teams']), 2)
        self.assertEqual(len(parsed['players']), 4)

        bos = next(t for t in parsed['teams'] if t['team_abbr'] == 'BOS')
        self.assertEqual(bos['points'], 110.0)
        self.assertEqual((bos['fgm'], bos['fga']), (40.0, 88.0))
        self.assertEqual((bos['fg3m'], bos['fg3a']), (15.0, 40.0))
        self.assertEqual((bos['ftm'], bos['fta']), (15.0, 20.0))
        self.assertEqual(bos['tov'], 14.0)
        self.assertEqual(bos['team_tov'], 2.0)
        self.assertEqual(bos['period'], 4)

        tatum = next(
            p for p in parsed['players'] if p['player_name'] == 'Jayson Tatum'
        )
        self.assertEqual(tatum['minutes'], 35.5)
        self.assertFalse(tatum['min_missing'])
        self.assertEqual(tatum['pts'], 30.0)
        self.assertEqual(tatum['plus_minus'], 10.0)

        dnp = next(
            p for p in parsed['players'] if p['player_name'] == 'DNP Guy'
        )
        self.assertTrue(dnp['min_missing'])
        zero_min = next(
            p for p in parsed['players'] if p['player_name'] == 'Zero Min Guy'
        )
        self.assertFalse(zero_min['min_missing'])
        self.assertEqual(zero_min['minutes'], 0.0)

    def test_update_is_incremental_and_uses_separate_metadata(self):
        collector = ESPNBoxscoreCollector(
            raw_dir=self.tmp, max_workers=1, max_retries=1, retry_delay=0
        )
        snapshot_metadata.record_snapshots(
            ['espn_injuries.csv'],
            snapshot_at='2026-12-31T00:00:00Z',
            raw_dir=self.tmp,
        )
        main_meta_before = snapshot_metadata.load_metadata(self.tmp)
        schedule = _schedule([
            {'game_id': 'g1', 'date': '2026-12-30T00:00Z',
             'status': 'STATUS_FINAL', 'season_type': 2},
            {'game_id': 'g2', 'date': '2026-12-30T00:00Z',
             'status': 'STATUS_SCHEDULED', 'season_type': 2},
            {'game_id': 'g3', 'date': '2026-12-30T00:00Z',
             'status': 'STATUS_FINAL', 'season_type': 1},
            {'game_id': 'g4', 'date': '2026-12-31T00:00Z',
             'status': 'STATUS_FINAL', 'season_type': 2},
        ])
        requested = []

        def fake_fetch(game_id):
            requested.append(game_id)
            return _make_payload()

        with patch.object(collector, '_request_summary', side_effect=fake_fetch):
            result = collector.update(schedule)

        self.assertEqual(requested, ['g1', 'g4'])
        self.assertTrue(result['updated'])
        self.assertEqual(result['fetched_games'], 2)
        self.assertEqual(result['total_games'], 2)
        team_df = pd.read_csv(
            os.path.join(self.tmp, 'espn_team_box.csv'), dtype={'game_id': str}
        )
        player_df = pd.read_csv(
            os.path.join(self.tmp, 'espn_player_box.csv'), dtype={'game_id': str}
        )
        self.assertEqual(set(team_df['game_id']), {'g1', 'g4'})
        self.assertEqual(set(player_df['game_id']), {'g1', 'g4'})
        self.assertEqual(len(team_df), 4)
        self.assertEqual(len(player_df), 8)

        self.assertEqual(snapshot_metadata.load_metadata(self.tmp), main_meta_before)
        sep_team = snapshot_metadata.get_snapshot_timestamp(
            'espn_team_box.csv', raw_dir=self.tmp,
            metadata_filename='espn_boxscore_meta.json',
        )
        sep_player = snapshot_metadata.get_snapshot_timestamp(
            'espn_player_box.csv', raw_dir=self.tmp,
            metadata_filename='espn_boxscore_meta.json',
        )
        self.assertIsNotNone(sep_team)
        self.assertEqual(sep_team, sep_player)
        self.assertIsNone(snapshot_metadata.get_snapshot_timestamp(
            'espn_team_box.csv', raw_dir=self.tmp
        ))
        self.assertNotIn('espn_team_box.csv', CACHE_MAX_AGE_HOURS)
        self.assertNotIn('espn_player_box.csv', CACHE_MAX_AGE_HOURS)

        # Second run with nothing new must not call the network or rewrite data.
        team_path = os.path.join(self.tmp, 'espn_team_box.csv')
        before_bytes = _read_bytes(team_path)
        meta_path = snapshot_metadata.metadata_path(
            self.tmp, 'espn_boxscore_meta.json'
        )
        before_meta = _read_bytes(meta_path)
        requested.clear()
        with patch.object(collector, '_request_summary', side_effect=fake_fetch):
            second = collector.update(schedule)
        self.assertEqual(requested, [])
        self.assertFalse(second['updated'])
        self.assertEqual(_read_bytes(team_path), before_bytes)
        self.assertEqual(_read_bytes(meta_path), before_meta)

        # A new final game is fetched alone and appended to existing rows.
        schedule2 = pd.concat([
            schedule,
            _schedule([{
                'game_id': 'g5', 'date': '2027-01-01T00:00Z',
                'status': 'STATUS_FINAL', 'season_type': 2,
            }]),
        ], ignore_index=True)
        with patch.object(collector, '_request_summary', side_effect=fake_fetch):
            third = collector.update(schedule2)
        self.assertEqual(requested, ['g5'])
        self.assertTrue(third['updated'])
        self.assertEqual(third['total_games'], 3)

    def test_cup_championship_is_excluded(self):
        collector = ESPNBoxscoreCollector(
            raw_dir=self.tmp, max_workers=1, max_retries=1, retry_delay=0
        )
        schedule = _schedule([{
            'game_id': 'cup', 'date': '2026-12-12T01:00Z',
            'status': 'STATUS_FINAL', 'season_type': 2,
        }])
        with patch.object(
            collector, '_request_summary',
            return_value=_make_payload('NBA Cup Championship'),
        ):
            result = collector.update(schedule)
        self.assertEqual(result['excluded_games'], 1)
        self.assertFalse(result['updated'])
        self.assertFalse(os.path.exists(
            os.path.join(self.tmp, 'espn_team_box.csv')
        ))

    def test_only_final_payloads_are_cached(self):
        collector = ESPNBoxscoreCollector(
            raw_dir=self.tmp, max_workers=1, max_retries=1, retry_delay=0
        )
        progress_payload = _make_payload()
        progress_payload['header']['competitions'][0]['status']['type'] = {
            'name': 'STATUS_IN_PROGRESS', 'state': 'in', 'completed': False,
        }
        schedule = _schedule([
            {'game_id': 'still-live', 'date': '2027-01-01T00:00Z',
             'status': 'STATUS_FINAL', 'season_type': 2},
            {'game_id': 'lagging-schedule', 'date': '2027-01-01T00:00Z',
             'status': 'STATUS_IN_PROGRESS', 'season_type': 2},
        ])
        payloads = {
            'still-live': progress_payload,
            'lagging-schedule': _make_payload(),
        }
        with patch.object(
            collector, '_request_summary',
            side_effect=lambda gid: payloads[gid],
        ):
            result = collector.update(schedule)
        self.assertTrue(result['updated'])
        self.assertEqual(result['fetched_games'], 1)
        self.assertEqual(result['not_final_games'], 1)
        team_df = pd.read_csv(
            os.path.join(self.tmp, 'espn_team_box.csv'), dtype={'game_id': str}
        )
        self.assertEqual(set(team_df['game_id']), {'lagging-schedule'})

    def test_traded_player_keeps_one_row_per_team(self):
        collector = ESPNBoxscoreCollector(
            raw_dir=self.tmp, max_workers=1, max_retries=1, retry_delay=0
        )
        payload1 = _make_payload()
        payload2 = _make_payload()
        bos_athletes = payload2['boxscore']['players'][0]['statistics'][0]['athletes']
        moved_player = copy.deepcopy(bos_athletes.pop(0))
        payload2['boxscore']['players'][1]['statistics'][0]['athletes'].append(
            moved_player
        )
        payloads = {'g1': payload1, 'g2': payload2}
        schedule = _schedule([
            {'game_id': 'g1', 'date': '2026-12-30T00:00Z',
             'status': 'STATUS_FINAL', 'season_type': 2},
            {'game_id': 'g2', 'date': '2027-01-01T00:00Z',
             'status': 'STATUS_FINAL', 'season_type': 2},
        ])
        with patch.object(
            collector, '_request_summary',
            side_effect=lambda gid: payloads[gid],
        ):
            collector.update(schedule)
        player_df = pd.read_csv(
            os.path.join(self.tmp, 'espn_player_box.csv'),
            dtype={'game_id': str, 'athlete_id': str},
        )
        tatum = player_df[player_df['athlete_id'] == '101']
        self.assertEqual(len(tatum), 2)
        self.assertEqual(set(tatum['team_abbr']), {'BOS', 'MIA'})

    def test_retry_then_success_and_no_retry_on_permanent_error(self):
        collector = ESPNBoxscoreCollector(
            raw_dir=self.tmp, max_retries=3, retry_delay=0,
            backoff_factor=2, timeout=1,
        )
        payload = _make_payload()
        responses = [
            requests.Timeout('timeout'),
            _FakeResponse(503, {}),
            _FakeResponse(200, payload),
        ]

        def fake_get(*args, **kwargs):
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        with patch('collectors.espn_boxscore_collector.requests.get',
                   side_effect=fake_get) as mock_get, \
                patch('collectors.espn_boxscore_collector.time.sleep'):
            result = collector._request_summary('g1')
        self.assertIsNotNone(result)
        self.assertEqual(mock_get.call_count, 3)

        with patch(
            'collectors.espn_boxscore_collector.requests.get',
            return_value=_FakeResponse(404, {}),
        ) as mock_get, \
                patch('collectors.espn_boxscore_collector.time.sleep'):
            result = collector._request_summary('missing')
        self.assertIsNone(result)
        self.assertEqual(mock_get.call_count, 1)

    def test_failure_does_not_overwrite_existing_cache(self):
        collector = ESPNBoxscoreCollector(
            raw_dir=self.tmp, max_workers=1, max_retries=1, retry_delay=0
        )
        schedule = _schedule([
            {'game_id': 'g1', 'date': '2026-12-30T00:00Z',
             'status': 'STATUS_FINAL', 'season_type': 2},
            {'game_id': 'g2', 'date': '2026-12-31T00:00Z',
             'status': 'STATUS_FINAL', 'season_type': 2},
        ])
        with patch.object(
            collector, '_request_summary', return_value=_make_payload()
        ):
            collector.update(schedule.iloc[[0]])
        team_path = os.path.join(self.tmp, 'espn_team_box.csv')
        player_path = os.path.join(self.tmp, 'espn_player_box.csv')
        meta_path = snapshot_metadata.metadata_path(
            self.tmp, 'espn_boxscore_meta.json'
        )
        before = (_read_bytes(team_path),
                  _read_bytes(player_path),
                  _read_bytes(meta_path))

        with patch.object(collector, '_request_summary', return_value=None):
            result = collector.update(schedule)
        self.assertFalse(result['updated'])
        self.assertEqual(result['failed_games'], 1)
        after = (_read_bytes(team_path),
                 _read_bytes(player_path),
                 _read_bytes(meta_path))
        self.assertEqual(before, after)

    def test_unreadable_existing_cache_is_not_overwritten(self):
        collector = ESPNBoxscoreCollector(
            raw_dir=self.tmp, max_workers=1, max_retries=1, retry_delay=0
        )
        team_path = os.path.join(self.tmp, 'espn_team_box.csv')
        with open(team_path, 'wb') as fh:
            fh.write(b'\xff\xfe\x00\x00')
        before = _read_bytes(team_path)
        schedule = _schedule([{
            'game_id': 'g1', 'date': '2026-12-30T00:00Z',
            'status': 'STATUS_FINAL', 'season_type': 2,
        }])
        with patch.object(
            collector, '_request_summary', return_value=_make_payload()
        ):
            with self.assertRaises(RuntimeError):
                collector.update(schedule)
        self.assertEqual(_read_bytes(team_path), before)
        self.assertFalse(os.path.exists(os.path.join(
            self.tmp, 'espn_boxscore_meta.json'
        )))

    def test_cmd_refresh_calls_boxscore_backup_and_isolates_failure(self):
        import main

        old_cwd = os.getcwd()
        os.chdir(self.tmp)
        try:
            os.makedirs(os.path.join(self.tmp, 'data', 'raw'), exist_ok=True)
            schedule = _schedule([{
                'game_id': 'g1', 'date': '2026-12-31T00:00Z',
                'status': 'STATUS_FINAL', 'season_type': 2,
            }])
            fake_espn = MagicMock()
            fake_espn.get_all_teams.return_value = pd.DataFrame([{'id': 1}])
            fake_espn.get_standings.return_value = pd.DataFrame([{'id': 1}])
            fake_espn.get_all_rosters.return_value = pd.DataFrame(
                [{'id': 1}]
            )
            fake_espn.get_scoreboard_range.return_value = schedule
            fake_sdv = MagicMock()
            fake_box = MagicMock()
            box_saw_schedule = []

            def fake_update():
                box_saw_schedule.append(os.path.exists(
                    os.path.join('data', 'raw', 'espn_recent_games.csv')
                ))
                return {'updated': False}

            fake_box.update.side_effect = fake_update
            args = SimpleNamespace(
                advanced_stats_only=False, skip_advanced_stats=True
            )
            with patch(
                'collectors.espn_collector.ESPNCollector',
                return_value=fake_espn,
            ), patch(
                'collectors.sdv_collector.SDVCollector',
                return_value=fake_sdv,
            ), patch(
                'collectors.espn_boxscore_collector.ESPNBoxscoreCollector',
                return_value=fake_box,
            ), patch(
                'processing.data_health.log_cache_health',
                return_value={},
            ):
                main.cmd_refresh(args)
                self.assertEqual(box_saw_schedule, [True])
                self.assertEqual(fake_box.update.call_count, 1)
                fake_sdv.save_raw_data.assert_called_once()

                fake_box.update.side_effect = RuntimeError('espresso machine')
                main.cmd_refresh(args)
                self.assertEqual(fake_sdv.save_raw_data.call_count, 2)

            meta = snapshot_metadata.load_metadata(
                os.path.join(self.tmp, 'data', 'raw')
            )
            self.assertIn('espn_recent_games.csv', meta)
            self.assertNotIn('espn_team_box.csv', meta)
            self.assertNotIn('espn_player_box.csv', meta)
        finally:
            os.chdir(old_cwd)


if __name__ == '__main__':
    unittest.main()
