"""Drive model: the chance of each drive result, given the state when the drive starts
and the two teams' pregame stats.

A multinomial logistic regression with a spline over field position, piecewise-linear
clock terms that interact with field position and score, and linear team-strength terms.

Usage:
    python -m src.drives      # walk-forward evaluation on 2012-2018
"""
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

from src.config import PROCESSED_DIR
from src.data_loader import load_pbp
from src.evaluate import TRAIN_START
from src.team_stats import normalize_teams

RESULTS = ["Touchdown", "Field goal", "Missed field goal", "Punt", "Turnover", "Turnover on downs",
           "Opp touchdown", "Safety", "End of half"]
SCRIMMAGE = ["pass", "run", "punt", "field_goal", "qb_kneel", "qb_spike"]
TEST_SEASONS = range(2012, 2019)  # tuning seasons only; 2019+ is the untouched holdout

# games_features columns (without home_/away_), taken from the team with / without the ball.
OFFENSE_STATS = ["off_epa_neutral", "off_success_rate", "off_pass_epa", "off_rush_epa", "off_sack_rate",
                 "off_explosive_rate", "off_turnovers", "off_rz_td_rate", "off_third_rate",
                 "off_pass_rate_neutral", "points_for", "qb_epa", "skill_missing", "elo_pre"]
DEFENSE_STATS = ["def_epa_neutral", "def_success_rate", "def_pass_epa", "def_rush_epa", "def_sack_rate",
                 "def_explosive_rate", "def_turnovers", "def_rz_td_rate", "def_third_rate",
                 "points_against", "def_missing", "elo_pre"]
TEAM_COLUMNS = [f"offense_{c}" for c in OFFENSE_STATS] + [f"defense_{c}" for c in DEFENSE_STATS]
# Game-level columns; rest_diff is the offense's rest days minus the defense's, at most 7 either way.
GAME_STATS = ["wind_mph", "precip_mm", "temp_f", "indoor", "rest_diff"]
# Tested on 2012-2018 and left out: line injuries, time of possession, quarterback change, penalties.
STATE_COLUMNS = ["start_yardline_100", "game_half", "start_half_seconds", "score_diff", "is_home"]


def build_drives(seasons) -> pd.DataFrame:
    """One row per drive with a scrimmage play, with its starting state, result and pregame stats."""
    pbp = load_pbp(seasons, columns=["game_id", "fixed_drive", "fixed_drive_result", "play_type", "posteam",
                                     "defteam", "yardline_100", "half_seconds_remaining", "game_half",
                                     "score_differential", "two_point_attempt"])
    half_end = pbp.groupby(["game_id", "game_half"]).half_seconds_remaining.min()
    # A two-point try is not a drive snap: after a return touchdown the *other* team runs it.
    plays = pbp[pbp.play_type.isin(SCRIMMAGE) & (pbp.two_point_attempt != 1)]
    g = plays.groupby(["game_id", "fixed_drive"], sort=False)
    d = g.head(1).rename(columns={
        "posteam": "offense", "defteam": "defense", "yardline_100": "start_yardline_100",
        "half_seconds_remaining": "start_half_seconds", "score_differential": "score_diff",
        "fixed_drive_result": "result"}).drop(columns=["play_type", "two_point_attempt"])
    d["end_yardline_100"] = g.yardline_100.tail(1).to_numpy()
    d = normalize_teams(d, ["offense", "defense"]).sort_values(["game_id", "fixed_drive"])

    following = d.groupby(["game_id", "game_half"])
    d["next_start_yardline_100"] = following.start_yardline_100.shift(-1)
    # Time used runs to the next drive's first snap (so it includes the kickoff), or to the end of the half.
    end = pd.Series(half_end.reindex(pd.MultiIndex.from_frame(d[["game_id", "game_half"]])).to_numpy(), d.index)
    end = end.where(d.game_half == "Overtime", 0)  # overtime can stop with time on the clock
    d["seconds"] = (d.start_half_seconds - following.start_half_seconds.shift(-1).fillna(end)).clip(lower=0)

    games = pd.read_parquet(PROCESSED_DIR / "games_features.parquet")
    d = d.merge(games[["game_id", "season", "gameday", "home_team", "neutral"]], on="game_id", validate="m:1")
    at_home = d.offense == d.home_team
    d["is_home"] = (at_home & ~d.neutral.astype(bool)).astype(int)  # 0 for both teams at a neutral site
    stats = games.set_index("game_id").loc[d.game_id]
    team = {}
    for role, cols, home_side in [("offense", OFFENSE_STATS, at_home), ("defense", DEFENSE_STATS, ~at_home)]:
        for c in cols:
            team[f"{role}_{c}"] = np.where(home_side, stats[f"home_{c}"], stats[f"away_{c}"])
    rest = (stats.home_rest - stats.away_rest).clip(-7, 7)
    team["rest_diff"] = np.where(at_home, rest, -rest)
    team.update({c: stats[c].to_numpy(float) for c in GAME_STATS if c != "rest_diff"})
    d = pd.concat([d, pd.DataFrame(team, index=d.index)], axis=1)
    d = d[d.result.isin(RESULTS)]  # one 2010 drive has no recorded result
    return d[["game_id", "season", "gameday", "fixed_drive", "offense", "defense", "is_home",
              "start_yardline_100", "game_half", "start_half_seconds", "score_diff", "result", "seconds",
              "end_yardline_100", "next_start_yardline_100"] + TEAM_COLUMNS + GAME_STATS].reset_index(drop=True)


def _hats(x, knots) -> np.ndarray:
    """Piecewise-linear basis: one column per knot, rows sum to 1."""
    return np.column_stack([np.interp(x, knots, e) for e in np.eye(len(knots))])


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)


def _overtime_as_regulation(df: pd.DataFrame, new_rule=True) -> pd.DataFrame:
    """Since 2012 an opening field goal no longer ends overtime, so two kinds of overtime drive are played
    like regulation ones: the opening possession (an ordinary drive) and a drive by a trailing team (its last
    chance, as in the final two minutes). Every other overtime drive is sudden death and stays as it is."""
    overtime, clock = df.game_half == "Overtime", df.start_half_seconds
    trailing = overtime & (df.score_diff < 0)
    # shortcut: the opening possession is recognized by a clock near 15:00 or 10:00, so a later drive starting
    # at 9:45-10:00 of a 15-minute overtime counts too; pass a possession number if that ever matters.
    opening = overtime & (df.score_diff == 0) & ((clock >= 885) | clock.between(585, 600)) & new_rule
    return df.assign(game_half=df.game_half.mask(trailing | opening, "Half2"),
                     start_half_seconds=clock.mask(trailing, clock.clip(upper=120)))


class DriveModel:
    # Settings chosen by walk-forward log loss on 2012, 2015 and 2018.
    FIELD_KNOTS = np.array([1, 10, 25, 45, 65, 80, 92, 99.0])
    COARSE_FIELD = [1, 35, 65, 99]
    CLOCK = [0, 20, 60, 120, 240, 600, 1800]
    COARSE_CLOCK = [0, 120, 300, 900, 1800]
    SCORE_EDGES = [-16.5, -8.5, -3.5, -0.5, 0.5, 3.5, 8.5, 16.5]
    C = 3.0
    TEAM_SCALE = 0.015  # < 1 means a stronger penalty on the many overlapping pregame stats than on the state terms

    def __init__(self, use_teams: bool = True):
        self.pregame = GAME_STATS + (TEAM_COLUMNS if use_teams else [])

    def _design(self, df: pd.DataFrame, new_rule=True) -> np.ndarray:
        df = _overtime_as_regulation(df, new_rule)
        yards = df.start_yardline_100.to_numpy(float)
        clock = df.start_half_seconds.to_numpy(float)
        # The end of the first half and the end of the game (or overtime) are played differently.
        late_half = (df.game_half != "Half1").to_numpy(float)[:, None]
        overtime = (df.game_half == "Overtime").to_numpy(float)[:, None]
        clock_field = _cross(_hats(clock, self.CLOCK), _hats(yards, self.COARSE_FIELD))
        score = np.eye(len(self.SCORE_EDGES) + 1)[np.digitize(df.score_diff, self.SCORE_EDGES)]
        clock_score = _cross(_hats(clock, self.COARSE_CLOCK), score)
        parts = [self.field_spline.transform(yards[:, None]), clock_field, clock_field * late_half,
                 score, clock_score * late_half, late_half, overtime, df[["is_home"]].to_numpy(float)]
        z = (df[self.pregame] - self.pregame_mean) / self.pregame_std
        return np.hstack(parts + [z.to_numpy(float) * self.TEAM_SCALE])

    def fit(self, drives: pd.DataFrame) -> "DriveModel":
        knots = self.FIELD_KNOTS[:, None]
        self.field_spline = SplineTransformer(knots=knots).fit(knots)
        self.pregame_mean, self.pregame_std = drives[self.pregame].mean(), drives[self.pregame].std()
        x = self._design(drives, new_rule=drives.season >= 2012)
        with np.errstate(all="ignore"):  # numpy on macOS raises false matmul warnings
            self.classifier = LogisticRegression(C=self.C, max_iter=2000).fit(x, drives.result)
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        with np.errstate(all="ignore"):
            p = self.classifier.predict_proba(self._design(df))
        return pd.DataFrame(p, df.index, self.classifier.classes_).reindex(columns=RESULTS, fill_value=0.0)


def fit_drive_model(train_drives: pd.DataFrame, use_teams: bool = True) -> DriveModel:
    return DriveModel(use_teams).fit(train_drives)


class FieldPositionBaseline:
    """Result frequencies by starting field position, with add-one smoothing."""
    BINS = [0, 20, 40, 60, 74, 79, 89, 94, 99]

    def __init__(self, drives: pd.DataFrame):
        bins = pd.cut(drives.start_yardline_100, self.BINS)
        counts = pd.crosstab(bins, drives.result, dropna=False).reindex(columns=RESULTS, fill_value=0) + 1
        self.shares = counts.div(counts.sum(axis=1), axis=0)

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.shares.iloc[pd.cut(df.start_yardline_100, self.BINS).cat.codes].set_axis(df.index)


def walk_forward(drives: pd.DataFrame, fit=fit_drive_model, test_seasons=TEST_SEASONS) -> pd.DataFrame:
    """Result probabilities for each test season from a model fitted on earlier seasons only."""
    return pd.concat([
        fit(drives[drives.season.between(TRAIN_START, season - 1)]).predict_proba(drives[drives.season == season])
        for season in test_seasons])


def log_loss(result: pd.Series, p: pd.DataFrame) -> float:
    chosen = p.to_numpy()[np.arange(len(p)), p.columns.get_indexer(result)]
    return float(-np.log(np.clip(chosen, 1e-15, 1)).mean())


def scoring_table(drives: pd.DataFrame, p: pd.DataFrame, by=()) -> pd.DataFrame:
    """Predicted vs actual % of drives ending in a touchdown or field goal, by starting field position."""
    start = pd.cut(drives.start_yardline_100, [0, 59, 74, 79, 89, 94, 99],
                   labels=["1-59", "60-74", "75-79", "80-89", "90-94", "95-99"]).rename("start")
    scored = pd.DataFrame({"predicted": 100 * p[["Touchdown", "Field goal"]].sum(axis=1),
                           "actual": 100 * drives.result.isin(["Touchdown", "Field goal"])})
    g = scored.groupby([*by, start], observed=True)
    table = g.mean()
    table["gap"] = table.predicted - table.actual
    table["std_error"] = g.actual.sem()  # sampling noise in the actual share
    table["drives"] = g.size()
    return table.round(2)


def good_vs_bad(drives: pd.DataFrame) -> pd.DataFrame:
    """Two drives from the same state: top offense vs bottom defense, then the reverse
    (average pregame stats of the best and worst tenth by neutral-situation EPA)."""
    off, dfn = drives.offense_off_epa_neutral, drives.defense_def_epa_neutral  # high EPA allowed = bad defense
    offense, defense = TEAM_COLUMNS[:len(OFFENSE_STATS)], TEAM_COLUMNS[len(OFFENSE_STATS):]
    good = pd.concat([drives.loc[off >= off.quantile(0.9), offense].mean(),
                      drives.loc[dfn >= dfn.quantile(0.9), defense].mean()])
    bad = pd.concat([drives.loc[off <= off.quantile(0.1), offense].mean(),
                     drives.loc[dfn <= dfn.quantile(0.1), defense].mean()])
    return pd.DataFrame([good, bad], index=["good offense, bad defense", "bad offense, good defense"]).assign(
        start_yardline_100=75, game_half="Half1", start_half_seconds=1200, score_diff=0, is_home=0,
        **drives[GAME_STATS].mean())


def main():
    drives = build_drives(range(TRAIN_START, TEST_SEASONS[-1] + 1))
    test = drives[drives.season.isin(TEST_SEASONS)]
    p = walk_forward(drives)
    base = log_loss(test.result, walk_forward(drives, FieldPositionBaseline))
    no_teams = log_loss(test.result, walk_forward(drives, lambda d: fit_drive_model(d, use_teams=False)))
    model = log_loss(test.result, p)
    print(f"Walk-forward log loss, {TEST_SEASONS[0]}-{TEST_SEASONS[-1]}, {len(test):,} drives")
    print(f"  field-position baseline  {base:.5f}\n  model without team stats {no_teams:.5f}\n"
          f"  model                    {model:.5f}\n  gain over baseline {base - model:.5f}, "
          f"from team stats alone {no_teams - model:.5f}")

    strength = pd.qcut(test.offense_off_epa_neutral, 3, labels=["weak", "average", "strong"]).rename("offense")
    clock = pd.Series(np.where(test.start_half_seconds <= 120, "last 2 min", "earlier"), test.index, name="clock")
    print("\nPredicted and actual % of drives ending in a touchdown or field goal")
    for by in ([], [strength], [clock]):
        print(scoring_table(test, p, by).to_string(), "\n")
    shares = pd.DataFrame({"predicted": p.mean(), "actual": test.result.value_counts(normalize=True)})
    print("Share of each result, %\n" + (100 * shares.reindex(RESULTS)).round(2).to_string())

    final = fit_drive_model(drives[drives.season < TEST_SEASONS[-1]])
    print("\nSame state (own 25, tied, 20:00 left in the first half), %\n"
          + (100 * final.predict_proba(good_vs_bad(test))).round(1).T.to_string())
    grid = test.sample(15_000, random_state=0)
    start = time.perf_counter()
    final.predict_proba(grid)
    print(f"\n15,000 rows predicted in {time.perf_counter() - start:.3f} s")


if __name__ == "__main__":
    main()
