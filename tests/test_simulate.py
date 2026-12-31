import json

import joblib
import numpy as np
import pandas as pd
import pytest

import src.simulate as simulate
from src.drives import RESULTS, TEAM_COLUMNS
from src.simulate import (DEFAULTS, END, FG, PUNT, SAFETY, TD, Simulator, build_history, build_matchups, home_win_chance,
                          load_games, neutralize, no_fakes, real_matchups, split_seasons)

DAY = pd.Timestamp("2012-11-04")
SETTINGS = {"td": 0.05, "fg": -0.05, "strength": 1.1, "home": 0.9, "noise": 0.1}


@pytest.fixture(scope="module")
def history():
    return build_history(range(2007, 2013))


@pytest.fixture(scope="module")
def sim(history):
    return Simulator(history, 2012)


@pytest.fixture(scope="module")
def matchups():
    return real_matchups([2012])


def pick(m, rows):
    return m[rows].reset_index(drop=True)


@pytest.fixture(scope="module")
def day(sim, matchups):
    m = pick(matchups, matchups.gameday == DAY)
    assert len(m) > 10
    return m, sim.play(m, SETTINGS, 300)


def test_same_seed_same_output_whatever_else_is_simulated(sim, matchups, day):
    m, out = day
    again = sim.play(m, SETTINGS, 300)
    assert (again["points"] == out["points"]).all() and (again["possession"] == out["possession"]).all()
    alone = sim.play(m.iloc[[6, 7]].reset_index(drop=True), SETTINGS, 300)
    assert (alone["points"][0] == out["points"][3]).all()
    assert (sim.play(m, SETTINGS, 300, seed=1)["points"] != out["points"]).any()


def test_results_on_or_after_the_date_change_nothing(history, day):
    """Scramble every result from the date on, and every pregame stat of later games."""
    m, out = day
    rng = np.random.default_rng(0)
    changed = {k: v.copy() for k, v in history.items()}
    d = changed["drives"]
    late = d.gameday >= DAY
    d.loc[late, "result"] = rng.choice(RESULTS, late.sum())
    d.loc[late, ["seconds", "score_diff", "next_start_yardline_100"]] = [900, 40, 1]
    dates = d.drop_duplicates("game_id").set_index("game_id").gameday
    kicks = changed["kicks"]
    kicks.loc[kicks.game_id.map(dates) >= DAY, "start"] = 1
    changed["tries"].loc[changed["tries"].season >= 2012, "good"] = False

    games = load_games([2011, 2012])
    games.loc[games.gameday >= DAY, ["home_score", "away_score", "home_win"]] = [99, 0, 1]
    stats = [c for c in games.columns if c.startswith(("home_off", "away_off", "home_def", "away_def", "home_elo", "home_qb_epa"))]
    games.loc[games.gameday > DAY, stats] = 9.0
    again = build_matchups(games)
    again = pick(again, again.gameday == DAY)
    pd.testing.assert_frame_equal(again, m)
    assert (Simulator(changed, 2012).play(again, SETTINGS, 300)["points"] == out["points"]).all()


def test_only_earlier_seasons_are_used(history, sim):
    assert sim.trained_through == 2011
    only_past = {k: v[v.season < 2012] for k, v in history.items()}
    assert np.array_equal(Simulator(only_past, 2012).grid, sim.grid)


def test_vegas_is_not_an_input(matchups):
    games = load_games([2011, 2012])
    games[["spread_line", "home_moneyline", "away_moneyline"]] = 0
    m = build_matchups(games)
    pd.testing.assert_frame_equal(m[m.season == 2012].reset_index(drop=True), matchups)


def test_saved_simulator_gives_identical_results(history, day, tmp_path, monkeypatch):
    monkeypatch.setattr(simulate, "MODEL_PATH", tmp_path / "simulator.joblib")
    simulate.save_simulator({k: v[v.season < 2012] for k, v in history.items()}, 2011, SETTINGS)
    bundle = joblib.load(tmp_path / "simulator.joblib")
    assert (bundle["simulator"].play(day[0], bundle["settings"], 300)["points"] == day[1]["points"]).all()


def test_grid_plus_offsets_equal_the_drive_model(sim, matchups):
    """The fast lookup must give the drive model's own chances, at clocks between grid points too."""
    m = matchups.iloc[40:42].reset_index(drop=True)
    offset, _ = sim._offsets(m.assign(fg_over_avg=m.avg_fg_over_avg, fourth_down_go_over_expected=m.avg_fourth_down_go_over_expected),
                              DEFAULTS)
    state = pd.DataFrame({"start_yardline_100": [75, 98], "game_half": ["Half1", "Half2"], "start_half_seconds": [1111, 200],
                          "score_diff": [0, -6]})
    direct = sim.model.predict_proba(m.join(state)).to_numpy()
    n = 200_000
    u = (np.arange(n) + 0.5) / n
    for i, s in state.iterrows():
        def full(x):
            return np.full(n, x)
        r = sim._draw(np.tile(offset[i], (n, 1)), full(i), full(s.score_diff), full(float(s.start_half_seconds)),
                      full(s.start_yardline_100), u, np.zeros(n, bool))
        assert np.allclose(np.bincount(r, minlength=len(RESULTS)) / n, direct[i], atol=1e-3)


def test_clock_and_scores_add_up(day):
    _, out = day
    margin = out["points"][..., 0] - out["points"][..., 1]
    seconds = out["possession"].sum(axis=2)
    assert seconds.min() == 3600 and seconds.max() <= 4500
    assert (seconds[margin == 0] == 4500).all()  # a tie needs a full overtime
    assert not (out["points"] == 1).any() and out["results"].sum() == out["drives"].sum()


def test_playoff_games_never_tie(sim, matchups):
    m = pick(matchups, matchups.playoff)
    points = sim.play(m, SETTINGS, 500, start=dict(half=1, clock=20, yard=80, home_diff=0, side=0))["points"]
    assert (points[..., 0] != points[..., 1]).all()


def overtime_wins(sim, m, monkeypatch, second_chance, first, second):
    """Force overtime, then the results of its first two drives; returns [home, away] points."""
    monkeypatch.setattr(simulate, "OVERTIME", {"regular": {2012: (15, second_chance)}, "playoff": {2012: (15, second_chance)}})
    drawn = iter([END, first, second] + [PUNT] * 200)
    monkeypatch.setattr(sim, "_draw", lambda *a: np.full(len(a[1]), next(drawn)))
    monkeypatch.setattr(sim, "_try", lambda lead, *a: np.ones(len(lead), int))
    out = sim.play(m, DEFAULTS, 1, start=dict(half=1, clock=5, yard=50, home_diff=0, side=0))
    return sorted(out["points"][0, 0]), out["drives"][0, 0]


def test_overtime_rules(sim, matchups, monkeypatch):
    m = matchups.iloc[:2].reset_index(drop=True)
    assert overtime_wins(sim, m, monkeypatch, False, TD, TD) == ([0, 6], 2)       # opening touchdown ends it
    assert overtime_wins(sim, m, monkeypatch, True, TD, PUNT) == ([0, 7], 3)      # now the other team gets the ball
    assert overtime_wins(sim, m, monkeypatch, False, FG, TD) == ([3, 6], 3)       # an opening field goal never ended it
    assert overtime_wins(sim, m, monkeypatch, True, SAFETY, TD) == ([0, 2], 2)
    assert overtime_wins(sim, m, monkeypatch, False, PUNT, FG) == ([0, 3], 3)     # then sudden death


def test_leading_team_kneels_out_the_clock(sim, matchups):
    m = matchups.iloc[:2].reset_index(drop=True)
    points = sim.play(m, SETTINGS, 500, start=dict(half=1, clock=35, yard=95, home_diff=1, side=0))["points"]
    assert home_win_chance(points) == 1


def test_groups(matchups):
    assert neutralize(matchups, simulate.GROUPS["Penalties"]) is None
    assert neutralize(matchups, simulate.GROUPS["Time of possession"]) is None
    m = neutralize(matchups, simulate.GROUPS["Punting"])
    assert (m.punt_yards_over_avg == m.avg_punt_yards_over_avg).all()
    grouped = {c for columns in simulate.GROUPS.values() for c in columns}
    assert set(TEAM_COLUMNS) <= grouped


def test_seasons_follow_from_the_last_finished_one():
    assert split_seasons(2018) == ([2012, 2013, 2014, 2015], [2016, 2017, 2018])
    assert split_seasons(2015) == ([2012], [2013, 2014, 2015])
    assert split_seasons(2026) == ([2020, 2021, 2022, 2023], [2024, 2025, 2026])


def test_saved_settings_use_no_season_after_the_one_they_name():
    params = json.loads((simulate.MODELS_DIR / "sim_params.json").read_text())
    assert params["adjusted_on"][-1] < params["chosen_on"][0]
    assert params["chosen_on"][-1] == params["trained_through"] and set(params["settings"]) == set(DEFAULTS)


def test_fake_games_cannot_be_scored():
    real = pd.DataFrame({"game_id": ["2012_01_DAL_NYG"]})
    assert no_fakes(real) is real
    for fake in (pd.DataFrame({"game_id": ["FAKE_1"]}), real.assign(synthetic=False)):
        with pytest.raises(ValueError):
            no_fakes(fake)


def test_yearly_update_starts_from_the_right_settings(tmp_path, monkeypatch):
    import json
    import src.simulate as sim
    path = tmp_path / "sim_params.json"
    monkeypatch.setattr(sim, "PARAMS_PATH", path)
    assert sim.starting_settings(2026) == sim.DEFAULTS  # nothing saved yet
    path.write_text(json.dumps({"trained_through": 2026, "settings": {"home": 2}, "previous_settings": {"home": 1}}))
    assert sim.starting_settings(2027) == {"home": 2}   # next year: last year's settings
    assert sim.starting_settings(2026) == {"home": 1}   # same year again: the same start as before
    assert sim.starting_settings(2018) == sim.DEFAULTS  # an earlier year never sees later settings


def test_live_and_backfilled_predictions_are_told_apart():
    import pandas as pd
    from src.config import ROOT
    from src.simulate import prediction_source
    live = pd.read_csv(ROOT / "reports" / "live_tracking.csv").groupby("source").game_id.first()
    d = pd.DataFrame({"game_id": [live["live"], live["backfill"], "2012_01_ATL_KC"]})
    assert list(prediction_source(d)) == ["live", "backfill", "walk-forward"]
