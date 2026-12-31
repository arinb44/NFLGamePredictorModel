import re

import numpy as np
import pandas as pd
import pytest

import src.synthetic as synthetic
from src.config import DATA_DIR, ROOT
from src.drives import build_drives
from src.simulate import (DEFAULTS, Simulator, build_history, comparable, load_games, real_matchups, replay_tables, score,
                          simulate_seasons)


@pytest.fixture(scope="module")
def history():
    return build_history(range(2007, 2012))


@pytest.fixture(scope="module")
def base(history):
    return Simulator(history, 2012)


@pytest.fixture(scope="module")
def league(base, history):
    rng = np.random.default_rng(0)
    teams = synthetic.fake_teams(history, rng)
    m = synthetic.fake_league(teams, history, range(2012, 2015), rng)
    return (teams, m) + synthetic.play_fake(base, m, DEFAULTS, 0)


def test_fake_rows_are_marked_and_kept_in_their_own_folder(league, tmp_path, monkeypatch):
    _, _, games, drives = league
    for d in (games, drives):
        assert d.game_id.str.startswith("FAKE_").all() and d.synthetic.all()
    assert synthetic.SYNTHETIC_DIR == DATA_DIR / "synthetic"
    monkeypatch.setattr(synthetic, "SYNTHETIC_DIR", tmp_path / "synthetic")
    synthetic.save_fake("x", games, drives)
    assert sorted(p.name for p in tmp_path.rglob("*.parquet")) == ["x_drives.parquet", "x_games.parquet"]


def test_fake_games_need_a_fake_id(base):
    with pytest.raises(ValueError):
        synthetic.play_fake(base, real_matchups([2012]).iloc[:4], DEFAULTS, 0)


def test_no_accuracy_figure_includes_a_fake_game(league, base, history):
    """Real loaders return no fake rows, no other module touches the fake folder, and scoring rejects fakes."""
    _, m, fake_games, fake_drives = league
    for real in (load_games(range(2007, 2013)), real_matchups([2012]), build_drives([2012]), *build_history([2012]).values()):
        assert "synthetic" not in real
        if "game_id" in real:
            assert not real.game_id.str.startswith("FAKE_").any()
    for path in (ROOT / "src").glob("*.py"):
        if path.name != "synthetic.py":
            assert not re.search(r"SYNTHETIC_DIR|data/synthetic|\"synthetic\" *[/)]", path.read_text()), path.name

    played, results = simulate_seasons({2012: base}, m, DEFAULTS, 20)
    played = played.merge(fake_games.drop(columns=["season", "synthetic"]), on="game_id")
    for figure in (lambda: score(played, results, fake_drives), lambda: replay_tables(played, results, fake_drives)):
        with pytest.raises(ValueError):
            figure()
    assert comparable(played, load_games([2012])).empty  # win predictions are matched to real games by id


def test_fake_drives_look_like_real_ones(league, history):
    drives, real = league[3], history["drives"]
    assert set(real.columns) - {"gameday", "fixed_drive", "offense", "defense", "end_yardline_100"} <= set(drives.columns)
    shares = pd.DataFrame({"fake": drives.result.value_counts(normalize=True), "real": real.result.value_counts(normalize=True)})
    assert (shares.fake - shares.real).abs().max() < 0.03


def test_known_team_strengths_are_recovered(league, base, history):
    teams, _, _, drives = league
    learned = Simulator({**history, "drives": drives}, 2015)
    true = synthetic.team_ratings(base, teams, history, DEFAULTS, 1000)
    found = synthetic.team_ratings(learned, teams, history, DEFAULTS, 1000)
    assert np.corrcoef(true, found)[0, 1] > 0.9
