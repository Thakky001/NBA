"""Tests for the display-only ESPN box-score derived stats builder."""

import hashlib
import os
import shutil
import tempfile
import unittest

import pandas as pd

from processing import snapshot_metadata
from processing.espn_derived import (
    POSSESSION_SCALE,
    SOURCE_LABEL,
    build_and_write,
    build_player_season,
    build_team_season,
    measure_backup_health,
)


TEAM_COLUMNS = [
    'game_id', 'game_date', 'team_id', 'team_name', 'team_abbr', 'home_away',
    'period', 'points', 'fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta', 'reb',
    'oreb', 'dreb', 'ast', 'stl', 'blk', 'tov', 'team_tov', 'pf',
]
PLAYER_COLUMNS = [
    'game_id', 'game_date', 'team_id', 'team_name', 'team_abbr', 'athlete_id',
    'player_name', 'did_not_play', 'min_missing', 'active', 'starter',
    'minutes', 'pts', 'fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta', 'reb',
    'ast', 'tov', 'stl', 'blk', 'oreb', 'dreb', 'pf', 'plus_minus',
]


def _team(game_id, date, tid, name, abbr, points, period=4, **overrides):
    row = {
        'game_id': game_id, 'game_date': date, 'team_id': tid,
        'team_name': name, 'team_abbr': abbr, 'home_away': 'home',
        'period': period, 'points': points, 'fgm': 40, 'fga': 80,
        'fg3m': 15, 'fg3a': 40, 'ftm': 15, 'fta': 20, 'reb': 45,
        'oreb': 8, 'dreb': 37, 'ast': 25, 'stl': 8, 'blk': 5, 'tov': 12,
        'team_tov': 2, 'pf': 18,
    }
    row.update(overrides)
    return row


def _player(game_id, date, tid, tname, tabbr, aid, name, minutes=30.0,
            did_not_play=False, min_missing=False, **overrides):
    row = {
        'game_id': game_id, 'game_date': date, 'team_id': tid,
        'team_name': tname, 'team_abbr': tabbr, 'athlete_id': aid,
        'player_name': name, 'did_not_play': did_not_play,
        'min_missing': min_missing, 'active': True, 'starter': False,
        'minutes': minutes, 'pts': 20, 'fgm': 8, 'fga': 16, 'fg3m': 2,
        'fg3a': 5, 'ftm': 2, 'fta': 3, 'reb': 5, 'ast': 4, 'tov': 2,
        'stl': 1, 'blk': 1, 'oreb': 1, 'dreb': 4, 'pf': 2,
        'plus_minus': 3,
    }
    row.update(overrides)
    return row


def _team_box():
    return pd.DataFrame([
        _team('g1', '2026-12-30T00:00Z', '1', 'Boston Celtics', 'BOS',
              110, **{'fga': 80, 'fta': 20, 'oreb': 8, 'tov': 12}),
        _team('g1', '2026-12-30T00:00Z', '2', 'Miami Heat', 'MIA',
              100, **{'fga': 85, 'fta': 18, 'oreb': 10, 'tov': 14}),
        _team('g2', '2027-01-01T00:00Z', '1', 'Boston Celtics', 'BOS',
              120, period=5,
              **{'fga': 90, 'fta': 25, 'oreb': 9, 'tov': 10}),
        _team('g2', '2027-01-01T00:00Z', '3', 'New York Knicks', 'NY',
              115, period=5),
        # Incomplete game: only one team row, must be ignored.
        _team('g3', '2027-01-02T00:00Z', '4', 'Los Angeles Lakers', 'LAL',
              99),
    ], columns=TEAM_COLUMNS)


def _player_box():
    return pd.DataFrame([
        _player('g1', '2026-12-30T00:00Z', '1', 'Boston Celtics', 'BOS',
                '101', 'Jayson Tatum', minutes=35.5, pts=30),
        _player('g2', '2027-01-01T00:00Z', '2', 'Miami Heat', 'MIA',
                '101', 'Jayson Tatum', minutes=30.0, pts=20),
        _player('g1', '2026-12-30T00:00Z', '1', 'Boston Celtics', 'BOS',
                '102', 'DNP Guy', minutes=0.0,
                did_not_play=True, min_missing=True, pts=0),
        _player('g1', '2026-12-30T00:00Z', '1', 'Boston Celtics', 'BOS',
                '103', 'Missing Min Guy', minutes=0.0,
                min_missing=True, pts=0),
        _player('g1', '2026-12-30T00:00Z', '1', 'Boston Celtics', 'BOS',
                '104', 'Zero Min Guy', minutes=0.0, pts=0),
        _player('g1', '2026-12-30T00:00Z', '2', 'Miami Heat', 'MIA',
                '105', 'Other Guy'),
        _player('g2', '2027-01-01T00:00Z', '3', 'New York Knicks', 'NY',
                '106', 'Knicks Guy'),
    ], columns=PLAYER_COLUMNS)


def _read_bytes(path):
    with open(path, 'rb') as fh:
        return fh.read()


class TestESPNTeamDerived(unittest.TestCase):

    def test_team_season_formulas_and_calibration(self):
        season = build_team_season(_team_box())
        self.assertEqual(
            set(season['team']),
            {'Boston Celtics', 'Miami Heat', 'New York Knicks'},
        )
        bos = season[season['team'] == 'Boston Celtics'].iloc[0]
        self.assertEqual(int(bos['games_played']), 2)
        self.assertEqual(int(bos['wins']), 2)
        self.assertEqual(int(bos['losses']), 0)
        raw_poss = (80 + 0.44 * 20 - 8 + 12) + (90 + 0.44 * 25 - 9 + 10)
        poss = round(raw_poss * POSSESSION_SCALE, 4)
        self.assertAlmostEqual(bos['poss'], poss, places=4)
        self.assertAlmostEqual(bos['minutes'], 505.0, places=4)
        self.assertAlmostEqual(bos['off_rating'], round(230 / poss * 100, 4), places=3)
        self.assertAlmostEqual(bos['def_rating'], round(215 / poss * 100, 4), places=3)
        self.assertAlmostEqual(
            bos['net_rating'], round(bos['off_rating'] - bos['def_rating'], 4),
            places=3,
        )
        self.assertAlmostEqual(bos['pace'], round(48 * poss / 101.0, 4), places=3)
        self.assertAlmostEqual(bos['points_pg'], 115.0, places=3)
        self.assertAlmostEqual(bos['opp_points_pg'], 107.5, places=3)
        self.assertEqual(bos['source'], SOURCE_LABEL)
        mia = season[season['team'] == 'Miami Heat'].iloc[0]
        self.assertEqual(int(mia['wins']), 0)
        self.assertEqual(int(mia['losses']), 1)

    def test_player_season_played_filter_and_traded_team(self):
        season = build_player_season(_player_box())
        by_name = season.set_index('player_name')
        self.assertEqual(len(season), 4)
        self.assertNotIn('DNP Guy', by_name.index)
        self.assertNotIn('Missing Min Guy', by_name.index)
        self.assertIn('Zero Min Guy', by_name.index)

        tatum = by_name.loc['Jayson Tatum']
        self.assertEqual(int(tatum['games_played']), 2)
        self.assertEqual(tatum['team_abbr'], 'MIA')
        self.assertAlmostEqual(tatum['minutes'], 65.5, places=3)
        self.assertAlmostEqual(tatum['points'], 50.0, places=3)
        eff_total = (
            50 + tatum['rebounds'] + tatum['assists'] + tatum['steals']
            + tatum['blocks'] - (tatum['fga'] - tatum['fgm'])
            - (tatum['fta'] - tatum['ftm']) - tatum['turnovers']
        )
        self.assertAlmostEqual(tatum['eff_pg'], round(eff_total / 2, 4), places=3)
        self.assertEqual(tatum['source'], SOURCE_LABEL)

        zero_min = by_name.loc['Zero Min Guy']
        self.assertEqual(int(zero_min['games_played']), 1)
        self.assertAlmostEqual(zero_min['minutes'], 0.0, places=3)


class TestESPNBuildAndHealth(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.raw = os.path.join(self.tmp, 'raw')
        self.derived = os.path.join(self.tmp, 'derived')
        os.makedirs(self.raw, exist_ok=True)
        _team_box().iloc[:4].to_csv(
            os.path.join(self.raw, 'espn_team_box.csv'), index=False
        )
        _player_box().to_csv(os.path.join(self.raw, 'espn_player_box.csv'), index=False)
        snapshot_metadata.record_snapshots(
            ['espn_team_box.csv', 'espn_player_box.csv'],
            snapshot_at='2027-01-01T04:00:00Z',
            raw_dir=self.raw,
            metadata_filename='espn_boxscore_meta.json',
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _schedule(self, extra_rows=()):
        rows = [
            {'game_id': 'g1', 'status': 'STATUS_FINAL', 'season_type': 2},
            {'game_id': 'g2', 'status': 'STATUS_FINAL', 'season_type': 2},
            # Known excluded Cup championship: not counted as pending.
            {'game_id': '401909456', 'status': 'STATUS_FINAL', 'season_type': 2},
            *extra_rows,
        ]
        pd.DataFrame(rows).to_csv(
            os.path.join(self.raw, 'espn_recent_games.csv'), index=False
        )

    def test_build_write_is_separate_idempotent_and_tracks_snapshot(self):
        snapshot_metadata.record_snapshots(
            ['espn_injuries.csv'],
            snapshot_at='2026-12-31T00:00:00Z',
            raw_dir=self.raw,
        )
        main_meta_path = snapshot_metadata.metadata_path(self.raw)
        before_main = _read_bytes(main_meta_path)

        result = build_and_write(
            raw_dir=self.raw, derived_dir=self.derived,
            snapshot_at='2027-01-01T04:05:00Z',
        )
        self.assertTrue(result['updated'])
        self.assertEqual(result['source_label'], SOURCE_LABEL)
        self.assertEqual(result['source_snapshot_at'], '2027-01-01T04:00:00Z')
        self.assertEqual(result['built_at'], '2027-01-01T04:05:00Z')
        self.assertEqual(result['games'], 2)
        self.assertEqual(result['team_rows'], 3)
        self.assertEqual(result['player_rows'], 4)
        self.assertEqual(result['possession_scale'], POSSESSION_SCALE)
        self.assertTrue(os.path.exists(
            os.path.join(self.derived, 'espn_team_season.csv')
        ))
        self.assertTrue(os.path.exists(
            os.path.join(self.derived, 'espn_player_season.csv')
        ))
        self.assertEqual(_read_bytes(main_meta_path), before_main)
        self.assertIsNone(snapshot_metadata.get_snapshot_timestamp(
            'espn_team_season.csv', raw_dir=self.raw
        ))

        team_path = os.path.join(self.derived, 'espn_team_season.csv')
        player_path = os.path.join(self.derived, 'espn_player_season.csv')
        meta_path = os.path.join(self.derived, 'espn_derived_meta.json')
        before = (_read_bytes(team_path), _read_bytes(player_path),
                  _read_bytes(meta_path))
        second = build_and_write(
            raw_dir=self.raw, derived_dir=self.derived,
            snapshot_at='2027-01-01T04:10:00Z',
        )
        self.assertFalse(second['updated'])
        self.assertEqual(
            (_read_bytes(team_path), _read_bytes(player_path),
             _read_bytes(meta_path)),
            before,
        )

        snapshot_metadata.record_snapshots(
            ['espn_team_box.csv', 'espn_player_box.csv'],
            snapshot_at='2027-01-01T05:00:00Z',
            raw_dir=self.raw,
            metadata_filename='espn_boxscore_meta.json',
        )
        third = build_and_write(
            raw_dir=self.raw, derived_dir=self.derived,
            snapshot_at='2027-01-01T05:01:00Z',
        )
        self.assertTrue(third['updated'])
        self.assertEqual(third['source_snapshot_at'], '2027-01-01T05:00:00Z')

    def test_build_failure_does_not_overwrite_existing_derived(self):
        build_and_write(
            raw_dir=self.raw, derived_dir=self.derived,
            snapshot_at='2027-01-01T04:05:00Z',
        )
        paths = [
            os.path.join(self.derived, 'espn_team_season.csv'),
            os.path.join(self.derived, 'espn_player_season.csv'),
            os.path.join(self.derived, 'espn_derived_meta.json'),
        ]
        before = [_read_bytes(p) for p in paths]
        with open(os.path.join(self.raw, 'espn_team_box.csv'), 'wb') as fh:
            fh.write(b'\xff\xfe\x00\x00')
        snapshot_metadata.record_snapshots(
            ['espn_team_box.csv', 'espn_player_box.csv'],
            snapshot_at='2027-01-01T05:00:00Z',
            raw_dir=self.raw,
            metadata_filename='espn_boxscore_meta.json',
        )
        with self.assertRaises(Exception):
            build_and_write(
                raw_dir=self.raw, derived_dir=self.derived,
                snapshot_at='2027-01-01T05:01:00Z',
            )
        self.assertEqual([_read_bytes(p) for p in paths], before)

    def test_health_reports_ok_then_warns_and_fails_closed(self):
        build_and_write(
            raw_dir=self.raw, derived_dir=self.derived,
            snapshot_at='2027-01-01T04:05:00Z',
        )
        self._schedule()
        health = measure_backup_health(
            raw_dir=self.raw, derived_dir=self.derived
        )
        self.assertTrue(health['ok'], health['errors'])
        self.assertEqual(health['status'], 'ok')
        self.assertEqual(health['games'], 2)
        self.assertEqual(health['team_rows'], 4)
        self.assertEqual(health['player_rows'], 7)
        self.assertEqual(health['pending_final_games'], 0)
        self.assertEqual(health['known_excluded_games'], 1)
        self.assertTrue(health['derived']['current'])

        # An incomplete single-team game row must fail structural health.
        with open(os.path.join(self.raw, 'espn_team_box.csv'), 'a',
                  encoding='utf-8') as fh:
            _team_box().iloc[4:].to_csv(fh, index=False, header=False)
        incomplete = measure_backup_health(
            raw_dir=self.raw, derived_dir=self.derived
        )
        self.assertFalse(incomplete['ok'])
        self.assertTrue(any(
            '2 * games' in err for err in incomplete['errors']
        ), incomplete['errors'])
        _team_box().iloc[:4].to_csv(
            os.path.join(self.raw, 'espn_team_box.csv'), index=False
        )

        # A single unknown missing final must warn too.
        self._schedule(extra_rows=[
            {'game_id': 'g9', 'status': 'STATUS_FINAL', 'season_type': 2},
        ])
        single = measure_backup_health(
            raw_dir=self.raw, derived_dir=self.derived
        )
        self.assertTrue(single['ok'])
        self.assertEqual(single['status'], 'warn')
        self.assertEqual(single['pending_final_games'], 1)
        self.assertEqual(single['known_excluded_games'], 1)
        self.assertTrue(single['warnings'])

        self._schedule(extra_rows=[
            {'game_id': 'g9', 'status': 'STATUS_FINAL', 'season_type': 2},
            {'game_id': 'g10', 'status': 'STATUS_FINAL', 'season_type': 2},
        ])
        warned = measure_backup_health(
            raw_dir=self.raw, derived_dir=self.derived
        )
        self.assertTrue(warned['ok'])
        self.assertEqual(warned['status'], 'warn')
        self.assertEqual(warned['pending_final_games'], 2)
        self.assertTrue(warned['warnings'])

        os.remove(os.path.join(self.derived, 'espn_derived_meta.json'))
        failed = measure_backup_health(
            raw_dir=self.raw, derived_dir=self.derived
        )
        self.assertFalse(failed['ok'])
        self.assertEqual(failed['status'], 'error')
        self.assertTrue(any('espn_derived_meta' in e for e in failed['errors']))

    def test_health_fails_closed_without_box_metadata(self):
        os.remove(os.path.join(self.raw, 'espn_boxscore_meta.json'))
        health = measure_backup_health(
            raw_dir=self.raw, derived_dir=self.derived
        )
        self.assertFalse(health['ok'])
        self.assertIn('missing or invalid espn_boxscore_meta.json', health['errors'])
        self.assertIsNone(health['metadata_timestamp'])

    def test_backup_and_derived_files_stay_out_of_freshness_gate(self):
        from processing.data_health import CACHE_MAX_AGE_HOURS
        for name in (
            'espn_team_box.csv',
            'espn_player_box.csv',
            'espn_derived_meta.json',
            'espn_team_season.csv',
            'espn_player_season.csv',
        ):
            self.assertNotIn(name, CACHE_MAX_AGE_HOURS)


if __name__ == '__main__':
    unittest.main()
