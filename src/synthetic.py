"""Fake games made by the simulator, to test the simulator itself.

Fake data is written only to data/synthetic/. Every row has synthetic=True and a game_id starting with
FAKE_, no loader of real data reads that folder, and src/simulate.py refuses to score a fake game.

Usage:
    python -m src.synthetic    # recovery test, rare situations, and real vs real plus fake training
"""
import warnings

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.drives import DEFENSE_STATS, GAME_STATS, OFFENSE_STATS, RESULTS
from src.evaluate import TRAIN_START
from src.simulate import (AVERAGED, DEFAULTS, FIRST_TEST_SEASON, HALVES, RATINGS, ROUND_SIMS, Simulator, build_history, home_win_chance,
                          load_games, load_params, real_matchups, run_rounds, score, simulate_seasons)

SYNTHETIC_DIR = DATA_DIR / "synthetic"
TEAMS = 32


def fake_teams(history: dict, rng) -> pd.DataFrame:
    """Teams with a drawn offense and defense strength, and the pregame stats a real team of that
    strength would show: each stat follows strength as closely as it does in the real data."""
    d = history["drives"]
    offense, defense, luck = rng.standard_normal(TEAMS), rng.standard_normal(TEAMS), rng.standard_normal
    teams = pd.DataFrame({"team": [f"T{i:02d}" for i in range(TEAMS)]})
    for role, stats, strength, key in (("offense", OFFENSE_STATS, offense, "offense_off_epa_neutral"),
                                       ("defense", DEFENSE_STATS, defense, "defense_def_epa_neutral")):
        for c in stats:
            x = d[f"{role}_{c}"]
            r = x.corr(d[key])
            teams[f"{role}_{c}"] = x.mean() + x.std() * (r * strength + np.sqrt(1 - r ** 2) * luck(TEAMS))
    teams["defense_elo_pre"] = teams.offense_elo_pre  # one Elo rating per team
    return teams


def _matchups(teams: pd.DataFrame, history: dict, pairs, game_ids, seasons, is_home, rng) -> pd.DataFrame:
    """The simulator's input (see simulate.build_matchups) for (home, away) pairs of fake teams."""
    home, away = np.array(pairs).T
    weather = history["drives"].drop_duplicates("game_id")[GAME_STATS].sample(len(home), replace=True, random_state=rng.integers(1e9))
    average = {**teams.drop(columns="team").mean(), **history["drives"][[f"avg_{c}" for c in RATINGS]].iloc[-1].set_axis(RATINGS)}
    sides = []
    for side, with_ball, other in ((0, home, away), (1, away, home)):
        m = pd.DataFrame({"game_id": game_ids, "season": seasons, "team": teams.team.to_numpy()[with_ball],
                          "playoff": False, "is_home": is_home * (1 - side)})
        m = m.assign(**{f"offense_{c}": teams[f"offense_{c}"].to_numpy()[with_ball] for c in OFFENSE_STATS},
                     **{f"defense_{c}": teams[f"defense_{c}"].to_numpy()[other] for c in DEFENSE_STATS},
                     **weather.reset_index(drop=True), **{c: average[c] for c in RATINGS}, synthetic=True)
        m["rest_diff"] *= 1 - 2 * side
        sides.append(m)
    m = pd.concat(sides, keys=[0, 1]).swaplevel().sort_index().reset_index(drop=True)
    return m.assign(**{f"avg_{c}": average[c] for c in AVERAGED})


def fake_league(teams, history, seasons, rng) -> pd.DataFrame:
    """Sixteen rounds a season, every team once a round, in random pairs."""
    pairs, ids, years = [], [], []
    for season in seasons:
        for week in range(1, 17):
            order = rng.permutation(TEAMS)
            for a, b in zip(order[::2], order[1::2]):
                pairs.append((a, b))
                ids.append(f"FAKE_{season}_{week:02d}_{teams.team[b]}_{teams.team[a]}")
                years.append(season)
    return _matchups(teams, history, pairs, ids, years, 1, rng)


def play_fake(sim: Simulator, m: pd.DataFrame, settings: dict, seed: int):
    """Play each game once. Returns games (final scores) and drives in the layout of drives.build_drives."""
    out = sim.play(m, settings, 1, seed, record=True)
    first = m.iloc[::2]
    games = pd.DataFrame({"game_id": first.game_id.to_numpy(), "season": first.season.to_numpy(),
                          "home_score": out["points"][:, 0, 0], "away_score": out["points"][:, 0, 1], "synthetic": True})
    d = out["log"].sort_values("game_id", kind="stable").reset_index(drop=True)
    d["result"] = np.array(RESULTS)[d.result.astype(int)]
    d["game_half"] = np.array(HALVES)[d.half.astype(int)]
    half = d.groupby(["game_id", "half"])
    d["next_start_yardline_100"], d["next_same"] = half.start_yardline_100.shift(-1), half.side.shift(-1) == d.side
    pregame = m.drop(columns=["team", "playoff", "gameday"], errors="ignore").assign(side=np.arange(len(m)) % 2)
    d = d.drop(columns=["half", "sim"]).merge(pregame.assign(synthetic=True), on=["game_id", "side"], validate="m:1")
    if not (games.game_id.str.startswith("FAKE_").all() and d.synthetic.all()):
        raise ValueError("fake games need FAKE_ ids")
    return games, d.drop(columns="side")


def save_fake(name: str, games: pd.DataFrame, drives: pd.DataFrame) -> None:
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    games.to_parquet(SYNTHETIC_DIR / f"{name}_games.parquet", index=False)
    drives.to_parquet(SYNTHETIC_DIR / f"{name}_drives.parquet", index=False)


def team_ratings(sim: Simulator, teams, history, settings, n: int) -> np.ndarray:
    """Each team's mean margin against a league-average opponent at a neutral site."""
    average = teams.drop(columns="team").mean().to_frame().T.assign(team="AVG")
    ids = [f"FAKE_rating_{t}" for t in teams.team]
    m = _matchups(pd.concat([teams, average], ignore_index=True), history, [(i, TEAMS) for i in range(TEAMS)], ids,
                  sim.season, 0, np.random.default_rng(0)).assign(rest_diff=0)
    points = sim.play(m, settings, n)["points"]
    return (points[..., 0] - points[..., 1]).mean(axis=1)


def recovery(base: Simulator, history: dict, seed: int = 0, n: int = ROUND_SIMS) -> dict:
    """Make seven fake seasons from known settings and team strengths, then try to find both again."""
    rng = np.random.default_rng(seed)
    truth = {"td": 0.15, "fg": -0.15, "strength": 1.4, "home": 1.5, "noise": 0.3}
    seasons = list(range(FIRST_TEST_SEASON, FIRST_TEST_SEASON + 7))  # labels only: every game is fake
    teams = fake_teams(history, rng)
    m = fake_league(teams, history, seasons, rng)
    games, drives = play_fake(base, m, truth, seed)
    save_fake("recovery", games, drives)
    print(f"{len(games):,} fake games labelled {seasons[0]}-{seasons[-1]}, {len(drives):,} drives; true settings {truth}")
    print("\n1. Settings: same drive model, rounds start from the defaults")
    found = run_rounds({s: base for s in seasons}, m, games, drives, seasons[:4], seasons[4:], DEFAULTS, n, fake=True)
    last = found["rounds"][-1]["settings"]
    print(pd.DataFrame([DEFAULTS, truth, found["best"]["settings"], last], ["start", "true", "kept", "last round"]).round(3).to_string())

    print("\n2. Team strengths: a new drive model trained only on the fake drives, then rounds")
    fake_history = {**history, "drives": drives}
    learned = Simulator(fake_history, seasons[4])  # trained on the first four fake seasons
    kept = run_rounds({s: learned for s in seasons}, m, games, drives, seasons[:4], seasons[4:], DEFAULTS, n, fake=True)["best"]["settings"]
    true = team_ratings(base, teams, history, truth, 4 * n)
    table = pd.DataFrame({"true": true, "before rounds": team_ratings(learned, teams, history, DEFAULTS, 4 * n),
                          "after rounds": team_ratings(learned, teams, history, kept, 4 * n)}, teams.team)
    print("Points better than an average team, five best and five worst\n"
          + table.sort_values("true", ascending=False).iloc[[0, 1, 2, 3, 4, -5, -4, -3, -2, -1]].round(1).T.to_string())
    for c in table.columns[1:]:
        print(f"{c}: correlation with the truth {table[c].corr(table.true):.3f}, typical error {(table[c] - table.true).abs().mean():.2f} "
              f"points, spread {table[c].std():.1f} (true {table.true.std():.1f})")
    return {"truth": truth, "kept": found["best"]["settings"], "table": table}


def rare_situations(sim: Simulator, history: dict, settings: dict, n: int = 20_000) -> pd.DataFrame:
    """Two average teams at a neutral site; the "home" side is the one described."""
    teams = history["drives"][[c for c in history["drives"] if c.startswith(("offense_", "defense_"))]].mean()
    teams = pd.DataFrame([teams] * 2).assign(team=["A", "B"])
    m = _matchups(teams.reset_index(drop=True), history, [(0, 1)], ["FAKE_rare"], sim.season, 0, np.random.default_rng(0))
    m[["wind_mph", "precip_mm", "temp_f", "indoor", "rest_diff"]] = [0, 0, 70, 1, 0]
    cases = {"Ordinary game": {},
             "Every drive starts at own 3": {"pin": {0: 97}},
             "Every drive starts at own 10": {"pin": {0: 90}},
             "Every drive starts at midfield": {"pin": {0: 50}},
             "One drive from own 2, 1st quarter, tied": {"start": dict(half=0, clock=1500, yard=98, home_diff=0, side=0)},
             "Down 8, 2:00 left, own 20": {"start": dict(half=1, clock=120, yard=80, home_diff=-8, side=0)},
             "Down 4, 1:00 left, own 3": {"start": dict(half=1, clock=60, yard=97, home_diff=-4, side=0)},
             "Tied, 0:30 left, own 40": {"start": dict(half=1, clock=30, yard=60, home_diff=0, side=0)},
             "Up 3, 1:00 left, own 5": {"start": dict(half=1, clock=60, yard=95, home_diff=3, side=0)},
             "Down 21 at halftime": {"start": dict(half=1, clock=1795, yard=75, home_diff=-21, side=0)}}
    rows = {}
    for name, case in cases.items():
        out = sim.play(m, settings, n, **case)
        first = pd.Series(out["start_result"][0]).value_counts(normalize=True).reindex(range(len(RESULTS)), fill_value=0)
        all_drives = out["results"][0].sum(axis=0) / out["results"][0].sum()
        share = 100 * (all_drives if "start" not in case else first.to_numpy())
        rows[name] = {"wins %": 100 * home_win_chance(out["points"]), "points": out["points"][0, :, 0].mean(),
                      "allowed": out["points"][0, :, 1].mean(), **dict(zip(RESULTS, share))}
    return pd.DataFrame(rows).T.round(1)


def real_vs_fake(history: dict, seasons, settings: dict, n: int = 4 * ROUND_SIMS) -> pd.DataFrame:
    """Train the drive model on real drives, or on real plus as many fake ones, and score both on real games.
    The fake games replay the matchups of earlier seasons with a simulator that has only seen earlier seasons."""
    finals = load_games(seasons)[["game_id", "home_score", "away_score"]]
    m = real_matchups(seasons)
    tables = {}
    for label in ("real only", "real plus fake"):
        sims = {}
        for season in seasons:
            sims[season] = Simulator(history, season)
            if label == "real plus fake":
                past = real_matchups(range(TRAIN_START, season))
                past = past.assign(game_id="FAKE_" + past.game_id)
                # Fake games use this season's rules, so they are labelled as recent ones.
                games, drives = play_fake(sims[season], past.assign(season=season), settings, seed=season)
                save_fake(f"extra_{season}", games, drives)
                sims[season] = Simulator(history, season, extra_drives=drives)
        played, results = simulate_seasons(sims, m, settings, n)
        played = played.merge(finals, on="game_id")
        tables[label] = {k: v for k, v in score(played, results, history["drives"]).items()
                         if k in ("error", "log_loss", "points_gap", "margin_gap", "result_gap")}
        tables[label]["games"] = len(played)
    return pd.DataFrame(tables).T


def main():
    warnings.filterwarnings("ignore")
    params = load_params()
    through, settings = params["trained_through"], params["settings"]
    history = build_history(range(TRAIN_START, through + 1))
    base = Simulator(history, through + 1)
    print("=== Recovery")
    recovery(base, history)
    print("\n=== Rare situations, two average teams at a neutral site. Drive results in % (all of the team's drives, "
          "or the first drive when the case starts mid-game)")
    print(rare_situations(base, history, settings).to_string())
    print(f"\n=== Drive model trained on real drives, or real plus fake; scored on real {params['chosen_on'][0]}-{params['chosen_on'][-1]} games")
    print(real_vs_fake(history, params["chosen_on"], settings).round(4).to_string())


if __name__ == "__main__":
    main()
