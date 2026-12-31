import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED_DIR
from src.data_loader import load_pbp
from src.drives import (GAME_STATS, RESULTS, SCRIMMAGE, STATE_COLUMNS, TEAM_COLUMNS, build_drives, fit_drive_model,
                        good_vs_bad, walk_forward)

INPUTS = STATE_COLUMNS + TEAM_COLUMNS + GAME_STATS


@pytest.fixture(scope="module")
def drives():
    return build_drives(range(2007, 2010))


@pytest.fixture(scope="module")
def model(drives):
    return fit_drive_model(drives)


def test_one_row_per_drive(drives):
    assert not drives.duplicated(["game_id", "fixed_drive"]).any()
    pbp = load_pbp(range(2007, 2010), columns=["game_id", "fixed_drive", "play_type", "two_point_attempt"])
    plays = pbp[pbp.play_type.isin(SCRIMMAGE) & (pbp.two_point_attempt != 1)]
    expected = set(plays[["game_id", "fixed_drive"]].itertuples(index=False, name=None))
    assert set(drives[["game_id", "fixed_drive"]].itertuples(index=False, name=None)) == expected
    assert set(drives.result) == set(RESULTS)
    assert drives[INPUTS + ["seconds", "end_yardline_100"]].notna().all().all()


def test_first_drives_of_a_known_game():
    """2012 opener week, ATL at KC: ATL touchdown from its 20, KC field goal from its 23."""
    d = build_drives([2012])
    a, b = d[d.game_id == "2012_01_ATL_KC"].iloc[:2].to_dict("records")
    assert (a["offense"], a["defense"], a["is_home"], a["result"]) == ("ATL", "KC", 0, "Touchdown")
    assert (a["start_yardline_100"], a["next_start_yardline_100"], a["seconds"]) == (80, 77, 375)
    assert (b["offense"], b["score_diff"], b["result"], b["next_start_yardline_100"]) == ("KC", -7, "Field goal", 24)
    games = pd.read_parquet(PROCESSED_DIR / "games_features.parquet").set_index("game_id").loc["2012_01_ATL_KC"]
    assert a["offense_off_epa_neutral"] == games.away_off_epa_neutral
    assert a["defense_def_epa_neutral"] == games.home_def_epa_neutral
    assert a["wind_mph"] == b["wind_mph"] == games.wind_mph
    # MIN had 14 days of rest and CHI 6; the difference is capped at 7 and seen from the offense.
    assert d[d.game_id == "2012_12_MIN_CHI"].groupby("offense").rest_diff.unique().to_dict() == {"MIN": [7], "CHI": [-7]}


def test_drives_chain_and_teams_match_the_game(drives):
    following = drives.groupby(["game_id", "game_half"])
    last = following.cumcount(ascending=False) == 0
    assert drives.next_start_yardline_100[last].isna().all()
    assert (drives.next_start_yardline_100[~last] == following.start_yardline_100.shift(-1)[~last]).all()
    # In regulation the time used by a half's drives adds up to the clock at its first snap.
    halves = drives[drives.game_half != "Overtime"].groupby(["game_id", "game_half"])
    assert (halves.seconds.sum() == halves.start_half_seconds.first()).mean() > 0.99
    # The defense's row in one drive and its offense row in another carry the same pregame rating.
    elo = pd.concat([drives[["game_id", "offense", "offense_elo_pre"]].set_axis(["g", "t", "elo"], axis=1),
                     drives[["game_id", "defense", "defense_elo_pre"]].set_axis(["g", "t", "elo"], axis=1)])
    assert (elo.groupby(["g", "t"]).elo.nunique() == 1).all()


def test_rows_sum_to_one_from_state_and_pregame_columns_only(drives, model):
    p = model.predict_proba(drives[INPUTS])
    assert list(p.columns) == RESULTS
    assert p.index.equals(drives.index)
    assert np.allclose(p.sum(axis=1), 1) and (p >= 0).all().all()


def test_walk_forward_never_trains_on_test_season_or_later(drives):
    trained_on = []

    class Spy:
        def __init__(self, train):
            trained_on.append(sorted(train.season.unique()))

        def predict_proba(self, df):
            return pd.DataFrame(1 / len(RESULTS), df.index, RESULTS)

    p = walk_forward(drives, Spy, [2008, 2009])
    assert trained_on == [[2007], [2007, 2008]]
    assert p.index.equals(drives.index[drives.season >= 2008])


def test_field_position_direction(drives, model):
    yards = [5, 20, 40, 60, 75, 90, 98]
    state = good_vs_bad(drives).iloc[[0] * len(yards)].assign(start_yardline_100=yards)
    p = model.predict_proba(state)
    assert np.all(np.diff(p["Touchdown"]) < 0)
    assert np.all(np.diff(p["Touchdown"] + p["Field goal"]) < 0)


def test_good_offense_against_bad_defense_scores_more(drives, model):
    p = model.predict_proba(good_vs_bad(drives))[["Touchdown", "Field goal"]].sum(axis=1)
    assert p.iloc[0] > p.iloc[1] + 0.05


def test_trailing_overtime_drive_does_not_punt(drives, model):
    state = good_vs_bad(drives).iloc[[0, 0]].assign(game_half="Overtime", start_half_seconds=500, score_diff=[0, -3])
    punt = model.predict_proba(state)["Punt"]
    assert punt.iloc[1] < 0.1 < punt.iloc[0]
