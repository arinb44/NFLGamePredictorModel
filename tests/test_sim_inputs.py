"""Simulator inputs: one row per team-game, no look-ahead, small samples near 0."""
import numpy as np
import pandas as pd
import pytest

import src.sim_inputs as si
from src.config import CURRENT_SEASON, PROCESSED_DIR

NEW_STATS = list(si.SETTINGS) + ["seconds_per_play", "ol_missing"] + si.PER_GAME_STATS
KICKERS = ["punter_id", "punter_name", "kicker_id", "kicker_name"]


@pytest.fixture(scope="module")
def plays():
    return si.load_plays()


@pytest.fixture(scope="module")
def full():
    return si.build_sim_inputs()


def test_one_row_per_team_game(full):
    games = pd.read_parquet(PROCESSED_DIR / "games_features.parquet")
    assert not full.duplicated(["game_id", "team"]).any()
    assert len(full) == 2 * len(games)
    assert (full.groupby("game_id").is_home.sum() == full.groupby("game_id").neutral.first().rsub(1)).all()

    g = games.set_index("game_id").loc["2026_12_SEA_SF"]
    r = full[full.game_id == "2026_12_SEA_SF"].set_index("team")
    assert r.loc["SF", "off_epa_per_play"] == g.home_off_epa_per_play
    assert r.loc["SEA", "elo_pre"] == g.away_elo_pre
    assert (r.loc["SEA", "opponent"], r.loc["SEA", "is_home"], r.loc["SF", "is_home"]) == ("SF", 0, 1)


def test_existing_stats_are_reshaped_not_recomputed(full):
    games = pd.read_parquet(PROCESSED_DIR / "games_features.parquet").set_index("game_id")
    team_cols = si.TEAM_STATS + [c[5:] for c in games if c.startswith(("home_off_", "home_def_"))]
    for side in ("home", "away"):
        rows = full.merge(games[f"{side}_team"].rename("team").reset_index(), on=["game_id", "team"]).set_index("game_id")
        for c in team_cols:
            pd.testing.assert_series_equal(rows[c], games.loc[rows.index, f"{side}_{c}"], check_names=False)
    assert "win" not in full  # home_win in games_features is the actual result


def test_unplayed_games_are_filled(full, plays):
    unplayed = full[(full.season == CURRENT_SEASON) & ~full.game_id.isin(plays.game_id)]
    if unplayed.empty:
        pytest.skip("season is over")
    assert unplayed[NEW_STATS + KICKERS].notna().all().all()
    assert full[NEW_STATS].notna().all().all()


# 2019-09-05 is a season opener; 2024-09-15 follows the 2024 kickoff rule change.
@pytest.mark.parametrize("cutoff", ["2019-09-05", "2024-09-15"])
def test_ignores_future(full, plays, cutoff, monkeypatch):
    cutoff = pd.Timestamp(cutoff)
    real_rows = si._team_rows

    def hidden_rows(games):
        rows = real_rows(games)
        stats = rows.columns.difference(si.GAME_COLUMNS + ["team", "opponent", "is_home"])
        rows[stats] = rows[stats].astype(float)
        rows.loc[rows.gameday > cutoff, stats] = np.nan
        return rows

    real_line = si.load_line_log

    def hidden_line():
        # Who dressed on the cutoff day is public before kickoff; his snaps are not.
        log = real_line()
        day = log.game_id.map(full.drop_duplicates("game_id").set_index("game_id").gameday)
        log.loc[day == cutoff, "value"] = np.nan
        return log[day <= cutoff]

    monkeypatch.setattr(si, "load_line_log", hidden_line)
    monkeypatch.setattr(si, "load_plays", lambda: plays[plays.gameday < cutoff].copy())
    monkeypatch.setattr(si, "_team_rows", hidden_rows)
    again = si.build_sim_inputs()
    day = full[full.gameday == cutoff]
    assert len(day) > 0, "pick a cutoff that is a game day"
    pd.testing.assert_frame_equal(day, again[again.gameday == cutoff], check_dtype=False,
                                  check_exact=False, rtol=1e-9)


def test_small_samples_shrink_and_ratings_follow_the_player():
    days = pd.date_range("2020-09-01", periods=400)
    log = pd.concat([pd.DataFrame({"punter_id": "veteran", "gameday": days, "x": 5.0}),
                     pd.DataFrame({"punter_id": "rookie", "gameday": days[-2:], "x": 5.0})])
    rows = pd.DataFrame({"punter_id": ["rookie", "veteran", "unknown", "veteran", None],
                         "team": ["A", "A", "A", "B", "A"],
                         "gameday": [days[-1] + pd.Timedelta(days=1)] * 3 + [days[0], days[0]]})
    rookie, veteran, unknown, first_game, nobody = si._pregame_avg(log, rows, "punter_id", 365, 50)
    assert 0 < rookie < 0.25 and 4 < veteran < 5
    assert unknown == first_game == nobody == 0  # first_game: that day's own play is not used
    moved = rows.iloc[[1]].assign(team="B")
    assert si._pregame_avg(log, moved, "punter_id", 365, 50)[0] == veteran


def test_punter_comes_from_an_earlier_game():
    day = pd.to_datetime(["2024-09-08"] * 3 + ["2024-09-15"])
    kicks = pd.DataFrame({"gameday": day, "posteam": "A", "play_type": "punt",
                          "punter_player_id": ["p1", "p1", "standin", "p2"],
                          "punter_player_name": ["P1", "P1", "S", "P2"]})
    rows = pd.DataFrame({"gameday": pd.to_datetime(["2024-09-08", "2024-09-15", "2024-09-22"]), "team": "A"})
    got = si._last_kicker(kicks, rows, "punter", ["punt"]).punter_id
    assert pd.isna(got[0]) and got[1] == "p1" and got[2] == "p2"


def test_missing_starter_counts_much_more_than_backup(monkeypatch):
    weeks = range(1, 13)
    rows = pd.DataFrame({"game_id": [f"g{w}" for w in weeks], "team": "A", "season": 2015, "week": weeks,
                         "gameday": pd.date_range("2015-09-13", periods=12, freq="7D")})
    log = pd.DataFrame([{"player_id": p, "name": p, "position_group": "T", "team": "A", "game_id": f"g{w}",
                         "season": 2015, "week": w, "value": v}
                        for w in range(1, 12) for p, v in (("starter", 1.0), ("backup", 0.05), ("other", 1.0))
                        if (p, w) not in (("starter", 10), ("backup", 11))])
    rosters = pd.DataFrame([{"season": 2015, "week": w, "team": "A", "gsis_id": p, "status": "ACT"}
                            for w in weeks for p in ("starter", "backup", "other")])
    outs = pd.DataFrame({"season": [2015], "week": [12], "team": ["A"], "player_id": ["starter"]})
    monkeypatch.setattr(si, "load_line_log", lambda: log)
    monkeypatch.setattr(si, "load_rosters", lambda seasons: rosters)
    monkeypatch.setattr(si, "load_report_outs", lambda seasons: outs)
    missing = si.line_availability(rows)["skill_missing"]
    assert missing[8] == 0                    # everyone plays
    assert 0.8 < missing[9] <= 1              # starter out
    assert 0 < missing[10] < 0.1              # backup out
    assert missing[11] > 0.5                  # not played yet: starter on the injury report


def test_line_injuries_start_in_2012(full):
    assert (full.loc[full.season < 2012, "ol_missing"] == 0).all()
    assert (full.loc[full.season == 2012].groupby("week").ol_missing.max().loc[2:] > 0).all()


def test_possession_and_penalties():
    plays = pd.DataFrame({
        "game_id": "g", "posteam": ["A", "A", "B", "A"], "defteam": ["B", "B", "A", "B"],
        "fixed_drive": [1, 1, 2, 3], "down": 1.0, "drive_time_of_possession": ["2:30", "2:30", "10:05", "0:15"],
        "penalty_team": ["A", "B", "A", None], "penalty_yards": [10.0, 5.0, 15.0, np.nan]})
    got = si._possession_and_penalties(plays).set_index("team")[si.PER_GAME_STATS]
    assert got.loc["A"].tolist() == [165, 10, 15]
    assert got.loc["B"].tolist() == [605, 0, 5]


def test_pace_stops_at_no_play_and_drops_long_gaps():
    plays = pd.DataFrame({
        "game_id": "g", "posteam": "A", "fixed_drive": 1, "qtr": 1, "wp": 0.5, "half_seconds_remaining": 900,
        "play_type": ["run", "no_play", "pass", "run", "punt"], "two_point_attempt": [0, np.nan, 0, 0, 0],
        "game_seconds_remaining": [3000, 2980, 2970, 2870, 2840]})
    # run to penalty 20 s, penalty to pass not counted, pass to run 100 s dropped, run to punt 30 s
    assert si._pace(plays).seconds_per_play.tolist() == [25]
