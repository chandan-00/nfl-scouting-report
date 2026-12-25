"""Weekly live reports: one per game, focus team's view, and only on complete data."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from conftest import RUN, build_db

from nfl_scout.live import data_ready, started_games, week_matchups


@pytest.fixture
def db(con):
    # Week 1: two games, both with play-by-play; FTN charts KC's plays only.
    build_db(
        con,
        [{}, {**RUN}, {"game_id": "2026_01_LV_LAC", "posteam": "LV", "defteam": "LAC"}],
        ftn=[{"nflverse_play_id": 1}, {"nflverse_play_id": 2}],
    )
    con.execute(
        """
        CREATE TABLE schedules AS SELECT * FROM (VALUES
          ('2026_01_DEN_KC', 2026, 'REG', 1, 'DEN', 'KC'),
          ('2026_01_LV_LAC', 2026, 'REG', 1, 'LV', 'LAC'),
          ('2026_02_KC_LV', 2026, 'REG', 2, 'KC', 'LV'),
          ('2026_02_BUF_DEN', 2026, 'REG', 2, 'BUF', 'DEN')
        ) t(game_id, season, game_type, week, away_team, home_team)
        """
    )
    return con


def test_one_report_per_game_from_the_home_team_or_the_focus_team(db):
    ms = week_matchups(db, 2026, 2, focus="BUF")
    assert [(m["team"], m["opponent"]) for m in ms] == [("BUF", "DEN"), ("LV", "KC")]
    assert all(m["through_week"] == 1 for m in ms)


def test_data_ready_needs_every_game_and_ftn_coverage(db):
    ok, problems = data_ready(db, 2026, 1)
    assert not ok
    assert any("FTN" in p for p in problems)  # LV-LAC play has no FTN row
    db.execute(
        "INSERT INTO ftn_charting SELECT * REPLACE ('2026_01_LV_LAC' AS nflverse_game_id, "
        "3 AS nflverse_play_id) FROM ftn_charting LIMIT 1"
    )
    assert data_ready(db, 2026, 1) == (True, [])


def test_data_ready_flags_a_game_without_play_by_play(db):
    db.execute("INSERT INTO schedules VALUES ('2026_01_NYJ_MIA', 2026, 'REG', 1, 'NYJ', 'MIA')")
    ok, problems = data_ready(db, 2026, 1)
    assert not ok and any("2 of 3 week-1 games" in p for p in problems)


def test_matchups_carry_the_home_team(db):
    ms = week_matchups(db, 2026, 2, focus="BUF")
    assert all(m["home"] in (m["team"], m["opponent"]) for m in ms)


def test_home_team_comes_from_the_schedule(db):
    from nfl_scout.live import home_team

    (m,) = [m for m in week_matchups(db, 2026, 2) if "BUF" in (m["team"], m["opponent"])]
    assert home_team(db, 2026, 2, "BUF", "DEN") == m["home"]
    assert home_team(db, 2026, 2, "BUF", "LV") is None  # not scheduled


def test_both_sides_gives_each_team_a_report_on_its_opponent(db):
    one = week_matchups(db, 2026, 2, focus="BUF")
    both = week_matchups(db, 2026, 2, focus="BUF", both_sides=True)
    assert len(both) == 2 * len(one)
    pairs = {(m["team"], m["opponent"]) for m in both}
    assert all((o, t) in pairs for t, o in pairs)
    assert both[0]["team"] == "BUF"  # the focus team still comes first
    assert all(m["home"] in (m["team"], m["opponent"]) for m in both)


def test_started_games_are_those_past_their_eastern_kickoff(con):
    con.execute(
        """
        CREATE TABLE schedules AS SELECT * FROM (VALUES
          ('early', 2026, 'REG', 16, '2026-12-25', '13:00'),
          ('now', 2026, 'REG', 16, '2026-12-25', '16:30'),
          ('late', 2026, 'REG', 16, '2026-12-25', '20:15'),
          ('no_time', 2026, 'REG', 16, '2026-12-25', NULL),
          ('other_week', 2026, 'REG', 15, '2026-12-20', '13:00')
        ) t(game_id, season, game_type, week, gameday, gametime)
        """
    )
    now = datetime(2026, 12, 25, 21, 30, tzinfo=ZoneInfo("UTC"))  # 16:30 Eastern
    assert started_games(con, 2026, 16, now) == {"early", "now"}
