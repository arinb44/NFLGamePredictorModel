"""Monte Carlo game simulator that replays real drives.

Each drive's result is drawn from the drive model (src/drives.py). The simulator then picks a real
past drive that had that result from a similar situation (field position, clock, score, half) and
copies what happened: the time it used and where the next team started. The teams' punter, kicker,
return, pace and fourth-down ratings shift the copied values. Games in season T only use drives
from seasons before T.

Usage:
    python -m src.simulate 2026_12_SEA_SF         # one game, with the saved simulator
    python -m src.simulate --train                # yearly update: training rounds, settings, fit, save
    python -m src.simulate --train --through 2018 # the same, as if 2018 were the last finished season
    python -m src.simulate --fit                  # refit on every finished season, settings unchanged
    python -m src.simulate --replay               # simulated vs actual on the tuning seasons
    python -m src.simulate --yearly-proof         # would updating every year have helped?
    python -m src.simulate --final-test           # 2019+ with frozen settings: run once, at the very end
"""
import argparse
import json
import platform
import warnings
import zlib
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import CURRENT_SEASON, MODELS_DIR, PROCESSED_DIR, ROOT
from src.data_loader import load_pbp
from src.drives import (DEFENSE_STATS, GAME_STATS, OFFENSE_STATS, RESULTS, SCRIMMAGE, TEAM_COLUMNS, build_drives,
                        fit_drive_model)
from src.evaluate import TRAIN_START, metrics
from src.team_stats import normalize_teams

PARAMS_PATH = MODELS_DIR / "sim_params.json"
MODEL_PATH = MODELS_DIR / "simulator.joblib"
N_SIMS = 10_000
ROUND_SIMS = 1_000
FIRST_TEST_SEASON = 2012  # five seasons of drives to learn from
CHECK_SEASONS = 3         # the most recent finished seasons decide which settings are kept
ADJUST_SEASONS = 4        # the seasons before those drive the adjustments
MAX_ROUNDS = 10
POOL_SEASONS = 5          # replayed drives come from the last few seasons, so slow trends stay small

# League rules by first season they applied. Add a row when a rule changes.
TOUCHBACK = {2007: 80, 2011: 80, 2016: 75, 2024: 70, 2025: 65}  # 2011: kickoffs moved to the 35
LONG_EXTRA_POINT = 2015
# season: (minutes, does the other team get the ball after an opening touchdown?)
OVERTIME = {"regular": {2012: (15, False), 2017: (10, False), 2025: (10, True)},
            "playoff": {2012: (15, False), 2022: (15, True)}}

TD, FG, MISS, PUNT, TURNOVER, DOWNS, OPP_TD, SAFETY, END = range(len(RESULTS))
HALVES = ["Half1", "Half2", "Overtime"]
RATINGS = ["punt_yards_over_avg", "fg_over_avg", "return_yards_over_avg", "fourth_down_go_over_expected",
           "seconds_per_play"]
AVERAGED = TEAM_COLUMNS + RATINGS

# td, fg: log-odds added to each result (scoring level). strength, home: multipliers on the drive model's
# team and home terms. noise: spread of a team's form on the day, in log-odds of a touchdown over a punt.
DEFAULTS = {"td": 0.0, "fg": 0.0, "strength": 1.0, "home": 1.0, "noise": 0.0}


def rule(table: dict, season: int):
    return table[max(s for s in table if s <= season)]


# ---------------------------------------------------------------- data

def load_games(seasons) -> pd.DataFrame:
    """Pregame columns, final scores and team names of real games."""
    g = pd.read_parquet(PROCESSED_DIR / "games_features.parquet")
    return g[g.season.isin(list(seasons))].reset_index(drop=True)


def build_matchups(games: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game (home team with the ball, then away team with the ball) holding the drive
    model's pregame columns, the ratings, and avg_* = the league average of each over the past year."""
    ratings = pd.read_parquet(PROCESSED_DIR / "sim_inputs.parquet", columns=["game_id", "team"] + RATINGS)
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        rest = (games[f"{side}_rest"] - games[f"{other}_rest"]).clip(-7, 7)
        rows = pd.DataFrame({
            "game_id": games.game_id, "season": games.season, "gameday": games.gameday, "team": games[f"{side}_team"],
            "playoff": games.game_type != "REG", "is_home": int(side == "home") * (1 - games.neutral.astype(int)),
            **{f"offense_{c}": games[f"{side}_{c}"] for c in OFFENSE_STATS},
            **{f"defense_{c}": games[f"{other}_{c}"] for c in DEFENSE_STATS},
            **{c: rest if c == "rest_diff" else games[c] for c in GAME_STATS}})
        sides.append(rows.merge(ratings, on=["game_id", "team"], how="left", validate="1:1"))
    m = pd.concat(sides, keys=[0, 1], names=["side", "game"]).swaplevel().sort_index().reset_index(drop=True)
    return m.join(_league_average(m))


def _league_average(m: pd.DataFrame) -> pd.DataFrame:
    """Mean of every column over the 365 days up to each game's date (all values are pregame)."""
    daily = m.groupby("gameday")[AVERAGED].agg(["sum", "count"]).rolling("365D").sum()
    mean = daily.xs("sum", axis=1, level=1) / daily.xs("count", axis=1, level=1)
    return mean.loc[m.gameday].set_axis(m.index).add_prefix("avg_")


def real_matchups(seasons) -> pd.DataFrame:
    """build_matchups for real games; loads one season more so the league average is complete."""
    m = build_matchups(load_games(range(min(seasons) - 1, max(seasons) + 1)))
    return m[m.season.isin(list(seasons))].reset_index(drop=True)


def build_history(seasons) -> dict:
    """The past the simulator replays: drives, kickoffs, and tries after touchdowns."""
    drives = build_drives(seasons)
    half = drives.groupby(["game_id", "game_half"])
    drives["next_same"] = half.offense.shift(-1) == drives.offense
    m = build_matchups(load_games(seasons))
    keep = ["game_id", "team"] + RATINGS + [f"avg_{c}" for c in RATINGS]
    drives = drives.merge(m[keep].rename(columns={"team": "offense"}), on=["game_id", "offense"], how="left")

    pbp = load_pbp(seasons, columns=["game_id", "season", "play_type", "posteam", "yardline_100", "touchback",
                                     "score_differential", "half_seconds_remaining", "game_half", "touchdown",
                                     "td_team", "two_point_attempt", "two_point_conv_result", "extra_point_result",
                                     "field_goal_result", "kick_distance"])
    pbp = normalize_teams(pbp, ["posteam", "td_team"])
    snap = pbp.play_type.isin(SCRIMMAGE) & (pbp.two_point_attempt != 1)
    following = pbp[["posteam", "yardline_100", "half_seconds_remaining"]].where(snap)
    following = following.groupby([pbp.game_id, pbp.game_half]).bfill()
    kicks = pd.DataFrame({
        "game_id": pbp.game_id, "season": pbp.season, "team": pbp.posteam, "half": pbp.game_half,
        "clock": pbp.half_seconds_remaining, "kicker_diff": -pbp.score_differential,
        "touchback": pbp.touchback == 1, "returned_td": (pbp.touchdown == 1) & (pbp.td_team == pbp.posteam),
        "kept": following.posteam != pbp.posteam, "start": following.yardline_100,
        "seconds": pbp.half_seconds_remaining - following.half_seconds_remaining})
    # yardline_100 of 80 is the free kick after a safety, which the replayed safeties already include.
    kicks = kicks[(pbp.play_type == "kickoff") & (pbp.yardline_100 != 80) & kicks.start.notna()]
    kicks = kicks.merge(m[["game_id", "team", "return_yards_over_avg"]], on=["game_id", "team"], how="left")

    two, kick = pbp.two_point_attempt == 1, pbp.extra_point_result.notna()
    short = pbp.field_goal_result.notna() & pbp.kick_distance.between(32, 34)  # stands in for a new, longer try
    tries = pd.DataFrame({
        "season": pbp.season, "kind": np.select([two, kick], ["two", "one"], "field goal"),
        "good": np.where(two, pbp.two_point_conv_result == "success",
                         (pbp.extra_point_result == "good") | (pbp.field_goal_result == "made")),
        "late": (pbp.game_half == "Half2") & (pbp.half_seconds_remaining < 900),
        "diff": pbp.score_differential})[two | kick | short]
    return {"drives": drives, "kicks": kicks.reset_index(drop=True), "tries": tries.reset_index(drop=True)}


def _before(history: dict, season: int) -> dict:
    return {k: v[v.season < season] for k, v in history.items()}


# ---------------------------------------------------------------- simulator

CLOCKS = np.array([0, 20, 60, 120, 240, 300, 600, 900, 1800])  # the drive model is linear between these
SCORES = [-20, -12, -5, -2, 0, 2, 5, 12, 20]  # one score per bin of the drive model
SCORE_BIN = np.digitize(np.arange(-100, 101), [-16.5, -8.5, -3.5, -0.5, 0.5, 3.5, 8.5, 16.5])
YARD_EDGES = [20.5, 40.5, 50.5, 60.5, 70.5, 79.5, 89.5]
LATE = 300        # under this many seconds only the share of the remaining clock is copied
KNEEL = 40        # a leading team runs out this many seconds
LAST_PLAY = 10    # with this little time left, results are drawn from real last plays


def _ols(x, y) -> np.ndarray:
    x = np.asarray(x, float)
    with np.errstate(all="ignore"):
        return np.linalg.lstsq(x, np.asarray(y, float), rcond=None)[0]


def _late_yards(yard):
    return np.digitize(yard, [40.5, 70.5])


class Pool:
    """Real drives grouped by situation and sorted by clock, for picking a similar one at once."""
    SHAPE = (2, len(RESULTS), 2, 5, 8)  # late, result, half, score, yards
    MIN_DRIVES, REACH = 25, 20

    def __init__(self, drives: pd.DataFrame):
        d = drives[drives.game_half != "Overtime"].sort_values("start_half_seconds")
        clock, seconds = d.start_half_seconds.to_numpy(float), d.seconds.to_numpy(float)
        result = d.result.map(RESULTS.index).to_numpy()
        keys = np.column_stack([clock <= LATE, result, *self._situation(
            clock, d.game_half == "Half2", d.score_diff, d.start_yardline_100)]).astype(int)
        usual = d.groupby("result").next_start_yardline_100.transform("mean").fillna(75)
        columns = {"seconds": seconds, "share": np.where(clock > 0, seconds / np.maximum(clock, 1), 1),
                   "yard": d.start_yardline_100.to_numpy(float),
                   "next": d.next_start_yardline_100.fillna(usual).to_numpy(float), "same": d.next_same.to_numpy(bool)}
        rows, self.first, self.size = [], np.zeros(self.SHAPE, int), np.zeros(self.SHAPE, int)
        at = 0
        for cell in np.ndindex(self.SHAPE):
            for used in ([0, 1, 2, 3, 4], [0, 1, 2, 4], [0, 1, 4], [0, 1], [1]):  # widen until there are enough
                found = np.flatnonzero((keys[:, used] == np.array(cell)[used]).all(axis=1))
                if len(found) >= self.MIN_DRIVES:
                    break
            rows.append(found)
            self.first[cell], self.size[cell] = at, len(found)
            at += len(found)
        order = np.concatenate(rows)
        cell_number = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
        self.key = cell_number * 4000 + clock[order]
        self.columns = {k: v[order] for k, v in columns.items()}

    @staticmethod
    def _situation(clock, second_half, diff, yard):
        late = np.asarray(clock) <= LATE
        score = np.where(late, np.asarray(diff) > 0, np.digitize(diff, [-8.5, -0.5, 0.5, 8.5]))
        return (np.asarray(second_half), np.where(second_half, score, 0),
                np.where(late, _late_yards(yard), np.digitize(yard, YARD_EDGES)))

    def pick(self, result, clock, second_half, diff, yard, u) -> dict:
        cell = ((clock <= LATE).astype(int), result, *(
            x.astype(int) for x in self._situation(clock, second_half, diff, yard)))
        first, size = self.first[cell], self.size[cell]
        near = np.searchsorted(self.key, np.ravel_multi_index(cell, self.SHAPE) * 4000 + clock)
        low = np.clip(near - self.REACH, first, np.maximum(first, first + size - 2 * self.REACH))
        width = np.minimum(first + size - low, 2 * self.REACH)
        row = low + np.minimum((u * width).astype(int), width - 1)
        return {k: v[row] for k, v in self.columns.items()}


class Simulator:
    """Everything needed to play games of `season`, fitted on seasons before it."""

    def __init__(self, history: dict, season: int, extra_drives: pd.DataFrame = None):
        """extra_drives (fake ones) train the drive model only; replays are always real."""
        past = _before(history, season)
        drives = past["drives"][past["drives"].season >= TRAIN_START]
        self.season, self.trained_through = season, int(drives.season.max())
        self.model = fit_drive_model(drives if extra_drives is None else pd.concat([drives, extra_drives]))
        recent = drives[drives.season >= season - POOL_SEASONS]
        self.pool = Pool(recent)
        self._fit_grid(drives)
        self._fit_last_plays(drives)
        self._fit_ratings(drives, past["kicks"])
        self._fit_kicks(past["kicks"])
        self._fit_tries(past["tries"])

    def _log_p(self, rows: pd.DataFrame) -> np.ndarray:
        return np.log(np.clip(self.model.predict_proba(rows).to_numpy(), 1e-300, 1))

    def _fit_grid(self, drives):
        """Log chances of every result for an average matchup, by half, score, clock and yard line."""
        self.reference = self.model.pregame_mean
        grid = pd.MultiIndex.from_product([HALVES, SCORES, CLOCKS, range(1, 100)], names=[
            "game_half", "score_diff", "start_half_seconds", "start_yardline_100"]).to_frame(index=False)
        # A trailing or opening overtime drive is played like a second-half one, so only the tied,
        # sudden-death kind needs the overtime rows; 0 score and no opening clock (600, 900) there.
        overtime = grid.game_half == "Overtime"
        grid.loc[overtime, "score_diff"] = 0
        grid.loc[overtime, "start_half_seconds"] = grid.start_half_seconds[overtime].replace({600: 601, 900: 884})
        rows = grid.assign(is_home=0, **self.reference)
        self.grid = self._log_p(rows).reshape(3, len(SCORES), len(CLOCKS), 99, len(RESULTS)).astype("float32")
        # How every result moves when a better matchup makes a touchdown one log-odds likelier than a punt.
        same_state = grid.iloc[[0]].assign(start_half_seconds=1200, is_home=0, **self.reference)
        varied = pd.concat([same_state] * 2000, ignore_index=True).assign(
            **drives[TEAM_COLUMNS].sample(2000, random_state=0).reset_index(drop=True))
        team = self._log_p(varied) - self._log_p(same_state)
        gap = team[:, TD] - team[:, PUNT]
        self.form = _ols(gap[:, None], team - team[:, [PUNT]])[0].astype("float32")

    def _fit_last_plays(self, drives):
        d = drives[(drives.start_half_seconds <= LAST_PLAY) & (drives.game_half != "Overtime") &
                   ((drives.game_half == "Half1") | (drives.score_diff <= 0))]
        counts = np.zeros((2, 3, len(RESULTS)))
        np.add.at(counts, ((d.game_half == "Half2").astype(int), _late_yards(d.start_yardline_100),
                           d.result.map(RESULTS.index)), 1)
        counts[..., END] += 1
        self.last_play = np.log(counts / counts.sum(axis=-1, keepdims=True) + 1e-9).astype("float32")

    def _fit_ratings(self, drives, kicks):
        """How much one unit of each special-teams, pace and fourth-down rating moves the outcome."""
        d = drives.reset_index(drop=True)
        dev = {c: (d[c] - d[f"avg_{c}"]).fillna(0) for c in RATINGS}
        field = np.eye(8)[np.digitize(d.start_yardline_100, YARD_EDGES)]
        other = d.next_start_yardline_100.notna() & ~d.next_same
        punts = other & (d.result == "Punt")
        self.effects = {"punt": _ols(np.column_stack([field, d.start_yardline_100, d.punt_yards_over_avg])[punts],
                                     d.next_start_yardline_100[punts])[-1]}
        # The next team starts further back when a drive began further forward than the copied one.
        self.carry = np.zeros(len(RESULTS))
        for r in (MISS, PUNT, TURNOVER, DOWNS):
            rows = other & (d.result == RESULTS[r])
            self.carry[r] = _ols(np.column_stack([np.ones(rows.sum()), d.start_yardline_100[rows]]),
                                 d.next_start_yardline_100[rows])[1]
        early = (d.start_half_seconds > 600) & d.result.isin(["Touchdown", "Field goal", "Punt"])
        usual = d[early].groupby(["result", np.digitize(d.start_yardline_100[early], YARD_EDGES)]).seconds.transform("mean")
        pace = dev["seconds_per_play"] / d.avg_seconds_per_play
        self.effects["pace"] = _ols(pace[early].to_numpy()[:, None], d.seconds[early] / usual - 1)[0]

        p = self.model.predict_proba(d).to_numpy()
        actual = np.eye(len(RESULTS))[d.result.map(RESULTS.index)]
        go = dev["fourth_down_go_over_expected"].to_numpy()[:, None]
        shift = _ols(go, actual - p)[0] / p.mean(axis=0)  # as a change in log chance per unit
        self.effects["go"] = np.where(np.isin(np.arange(len(RESULTS)), [TD, FG, MISS, PUNT, DOWNS]), shift, 0)
        tried = d.result.isin(["Field goal", "Missed field goal"])
        made = p[tried, FG] / (p[tried, FG] + p[tried, MISS])
        slope = _ols(d.fg_over_avg[tried].to_numpy()[:, None], (d.result[tried] == "Field goal") - made)[0]
        self.made = made.mean()
        # As a change in log-odds of making it; a better kicker never hurts, so noise below 0 counts as 0.
        self.effects["fg"] = max(slope, 0) / (self.made * (1 - self.made))

        k = kicks[~kicks.touchback & ~kicks.kept & ~kicks.returned_td]
        within = k[["return_yards_over_avg", "start"]] - k.groupby("season")[["return_yards_over_avg", "start"]].transform("mean")
        self.effects["return"] = _ols(within[["return_yards_over_avg"]], within.start)[0]

    @staticmethod
    def _kick_kind(second_half, clock, kicker_diff):
        """0 ordinary, 1 desperate (likely onside), 2 behind late, 3 running out the half."""
        behind = second_half & (clock <= LATE) & (kicker_diff < 0) & (kicker_diff >= -16)
        desperate = behind & (clock <= 120) & (kicker_diff >= -8)
        return np.select([desperate, behind, clock <= 30], [1, 2, 3], 0)

    def _fit_kicks(self, kicks):
        regime = max(s for s in TOUCHBACK if s <= self.season)
        same_rule = kicks[kicks.season >= regime]
        # shortcut: in a rule's first season the last rule's kicks are used with the touchback moved, which
        # misses any change in how often kicks are returned; fine again one season later.
        k = same_rule if len(same_rule) else kicks[kicks.season >= max(s for s in TOUCHBACK if s < regime)]
        k = k[k.season >= self.season - POOL_SEASONS]
        moved = rule(TOUCHBACK, self.season) - k.season.map(lambda s: rule(TOUCHBACK, s))
        kind = self._kick_kind(k.half == "Half2", k.clock, k.kicker_diff)
        self.kicks = []
        for i in range(4):
            # Too few squib or onside kicks yet: use all kicks.
            use = kind == i if (kind == i).sum() >= 15 else np.ones(len(k), bool)
            self.kicks.append({"start": (k.start + moved * k.touchback)[use].to_numpy(float),
                               "kept": k.kept[use].to_numpy(bool), "returned_td": k.returned_td[use].to_numpy(bool),
                               "touchback": k.touchback[use].to_numpy(bool),
                               "seconds": k.seconds[use].clip(0, 15).to_numpy(float)})

    def _fit_tries(self, tries):
        recent = tries[tries.season >= self.season - POOL_SEASONS]
        one = tries[tries.kind == "one"]
        long_rule = one[one.season >= LONG_EXTRA_POINT]
        if self.season >= LONG_EXTRA_POINT:
            one = long_rule if len(long_rule) else tries[tries.kind == "field goal"]
        self.one_good = one[one.season >= self.season - POOL_SEASONS].good.mean()
        two = tries[tries.kind == "two"]
        self.two_good = two.good.mean()
        # Chance of going for two by the lead after the touchdown (-30..30), before and in the fourth quarter.
        t = recent[recent.kind != "field goal"]
        counts = np.zeros((2, 61, 2))
        np.add.at(counts, (t.late.astype(int), t["diff"].clip(-30, 30).astype(int) + 30, (t.kind == "two").astype(int)), 1)
        usual = counts[..., 1].sum(axis=1, keepdims=True) / counts.sum(axis=(1, 2))[:, None]
        self.go_for_two = (counts[..., 1] + 5 * usual) / (counts.sum(axis=-1) + 5)

    # -------------------------------------------------------- playing

    def _offsets(self, m: pd.DataFrame, settings: dict):
        """What each matchup adds to the grid's log chances (rows as in m), and its ratings minus the league average."""
        average = m[[f"avg_{c}" for c in TEAM_COLUMNS]].set_axis(TEAM_COLUMNS, axis=1)
        base = pd.DataFrame({c: self.reference[c] for c in GAME_STATS}, m.index).assign(
            is_home=0, start_yardline_100=75, game_half="Half1", start_half_seconds=1200, score_diff=0)
        league = self._log_p(base.join(average))
        # The drive model adds its terms up, so one state is enough to read each part off exactly.
        team = self._log_p(base.join(m[TEAM_COLUMNS])) - league
        home = self._log_p(base.join(average).assign(is_home=m.is_home)) - league
        weather = self._log_p(base.join(average).assign(**{c: m[c] for c in GAME_STATS})) - league
        reference = self._log_p(base.assign(**self.reference))
        out = league - reference + settings["strength"] * team + settings["home"] * home + weather
        out[:, TD] += settings["td"]
        out[:, FG] += settings["fg"]
        dev = {c: (m[c] - m[f"avg_{c}"]).fillna(0).to_numpy() for c in RATINGS}
        out += dev["fourth_down_go_over_expected"][:, None] * self.effects["go"]
        kicker = self.effects["fg"] * dev["fg_over_avg"]  # moves kicks between made and missed only
        out[:, FG] += kicker * (1 - self.made)
        out[:, MISS] -= kicker * self.made
        return (out - out.mean(axis=1, keepdims=True)).astype("float32"), dev

    def play(self, m: pd.DataFrame, settings: dict, n: int = N_SIMS, seed: int = 0, record: bool = False,
             start: dict = None, pin: dict = None) -> dict:
        """Play every game of m (from build_matchups) n times. Each game has its own random stream, so its
        result does not depend on the other games. start = {half, clock, yard, home_diff, side} begins in
        the middle of a game; pin = {side: yard line} makes all of that side's drives start there.
        Returns points [game, sim, side], seconds with the ball, drives, and drive results by start."""
        per_batch = max(1, 60_000 // n)
        parts = [self._play(m.iloc[2 * i:2 * (i + per_batch)].reset_index(drop=True), settings, n, seed, record, start, pin)
                 for i in range(0, len(m) // 2, per_batch)]
        out = {k: np.concatenate([p[k] for p in parts]) for k in ("points", "possession", "drives")}
        out["results"] = sum(p["results"] for p in parts)
        out["start_result"] = np.concatenate([p["start_result"] for p in parts])
        if record:
            out["log"] = pd.concat([p["log"] for p in parts], ignore_index=True)
        return out

    def _play(self, m, settings, n, seed, record, start, pin):
        games = m.game_id.to_numpy()[::2]
        G, N = len(games), len(games) * n
        streams = [np.random.default_rng([seed, zlib.crc32(g.encode())]) for g in games]
        game = np.repeat(np.arange(G), n)
        offset, dev = self._offsets(m, settings)
        dev = {k: v.astype("float32") for k, v in dev.items()}
        slow = 1 + self.effects["pace"] * dev["seconds_per_play"] / m.avg_seconds_per_play.to_numpy()
        form = np.concatenate([r.standard_normal((n, 2), dtype="float32") for r in streams]) * settings["noise"]
        toss = np.concatenate([r.random((n, 2)) for r in streams]) < 0.5
        playoff = m.playoff.to_numpy()[::2][game]
        season = int(m.season.iloc[0])
        minutes, second_chance = (np.where(playoff, rule(OVERTIME["playoff"], season)[i],
                                           rule(OVERTIME["regular"], season)[i]) for i in (0, 1))

        points = np.zeros((N, 2), int)
        possession = np.zeros((N, 2))
        n_drives = np.zeros(N, int)
        results = np.zeros((2, 100, len(RESULTS)), int)
        side = toss[:, 0].astype(int)          # team with the ball; 0 = home
        second_half_side = 1 - side
        half, clock = np.zeros(N, int), np.full(N, 1800.0)
        yard = np.full(N, 75)
        overtime_drives = np.zeros(N, int)
        kickoff = np.ones(N, bool)             # this drive begins a half
        if start:
            half[:], clock[:], yard[:] = start["half"], start["clock"], start["yard"]
            side[:], kickoff[:] = start["side"], False
            points[:, 0], points[:, 1] = max(start["home_diff"], 0), max(-start["home_diff"], 0)
        start_result = np.full(N, -1)
        alive, log = np.arange(N), []

        for step in range(200):
            if not len(alive):
                break
            u = np.concatenate([r.random((n, 5), dtype="float32") for r in streams])[alive]
            a = alive
            opening = kickoff[a]
            if opening.any():
                i = a[opening]
                yard[i], side[i], used, _ = self._kick(m, game[i], 1 - side[i], np.zeros(len(i), int), u[opening, 2], dev)
                clock[i] -= used
                possession[i, side[i]] += used
                kickoff[i] = False
            s = side[a]
            if pin:
                for pinned, line in pin.items():
                    yard[a[s == pinned]] = line
            row = 2 * game[a] + s
            y, c, h = yard[a], clock[a], half[a]
            diff = points[a, s] - points[a, 1 - s]
            in_overtime = h == 2
            chase = in_overtime & (diff < 0)  # last chance: played like the final two minutes
            sudden = in_overtime & (diff == 0) & (overtime_drives[a] > 0)
            c_seen = np.where(chase, np.minimum(c, 120), c)
            # A playoff overtime never runs out, so nobody plays for the clock while tied.
            c_seen = np.where(in_overtime & playoff[a] & ~chase, 880, c_seen)
            kind = np.where(sudden, 2, np.minimum(h, 1))

            r = self._draw(offset[row] + form[a, s][:, None] * self.form, kind, diff, c_seen, y, u[:, 0], in_overtime)
            picked = self.pool.pick(r, c_seen, kind > 0, diff, y, u[:, 1])
            used = np.where(c_seen <= LATE, picked["share"] * c_seen, picked["seconds"] * slow[row])
            used = np.where((r == END) | (used > c), c, np.round(used))
            left = c - used
            possession[a, s] += used
            n_drives[a] += 1
            np.add.at(results, (s, y, r), 1)
            if step == 0:
                start_result[a] = r
            if record:
                log.append(np.column_stack([a, s, y, h, c, diff, r, used]))
            clock[a] = left
            overtime_drives[a] += in_overtime

            # Points
            points[a[r == FG], s[r == FG]] += 3
            points[a[r == SAFETY], 1 - s[r == SAFETY]] += 2
            scored = (r == TD) | (r == OPP_TD)
            scorer = np.where(r == TD, s, 1 - s)
            points[a[scored], scorer[scored]] += 6
            margin = points[a, 0] - points[a, 1]
            wins_now = in_overtime & (margin != 0) & (
                (overtime_drives[a] > 1) | (r == OPP_TD) | (r == SAFETY) | ((r == TD) & ~second_chance[a]))
            i = scored & ~wins_now
            points[a[i], scorer[i]] += self._try(points[a[i], scorer[i]] - points[a[i], 1 - scorer[i]],
                                                 (h[i] == 1) & (left[i] < 900), u[i, 3], u[i, 4])

            # Who starts next, and where
            new_side = np.where(picked["same"], s, 1 - s)
            shift = self.carry[r] * (y - picked["yard"]) + (r == PUNT) * self.effects["punt"] * dev["punt_yards_over_avg"][row]
            yard[a] = np.clip(np.round(picked["next"] + ~picked["same"] * shift), 1, 99)
            kicks = scored | (r == FG)
            i, kicker = a[kicks], np.where(r == FG, s, scorer)[kicks]
            behind = points[i, kicker] - points[i, 1 - kicker]
            how = self._kick_kind(half[i] == 1, clock[i], behind)
            how[half[i] == 2] = 0
            # No time left means no kickoff to return.
            yard[i], new_side[kicks], _, returned = self._kick(m, game[i], kicker, how, u[kicks, 2], dev)
            returned &= (clock[i] > 0) & (half[i] < 2)
            j, scorer2 = i[returned], 1 - kicker[returned]
            points[j, scorer2] += 6
            points[j, scorer2] += self._try(points[j, scorer2] - points[j, 1 - scorer2], (half[j] == 1) & (clock[j] < 900),
                                            u[kicks, 4][returned], u[kicks, 3][returned])
            again = new_side[kicks]
            again[returned] = kicker[returned]  # the returning team now kicks off
            new_side[kicks] = again
            side[a] = new_side

            # End of a half, the game or overtime
            level = points[a, 0] == points[a, 1]
            done = left <= 0
            to_half2 = done & (h == 0)
            i = a[to_half2]
            half[i], clock[i], side[i], kickoff[i] = 1, 1800, second_half_side[i], True
            to_overtime = done & (h == 1) & level
            i = a[to_overtime]
            half[i], clock[i], side[i], kickoff[i] = 2, minutes[i] * 60, toss[i, 1], True
            clock[a[done & in_overtime & playoff[a] & level]] = 900
            over = wins_now | (done & (h == 1) & ~level) | (done & in_overtime & ~(playoff[a] & level))
            alive = a[~over]

        out = {"points": points.reshape(G, n, 2), "possession": possession.reshape(G, n, 2),
               "drives": n_drives.reshape(G, n), "results": results, "start_result": start_result.reshape(G, n)}
        if record:
            log = pd.DataFrame(np.concatenate(log), columns=[
                "run", "side", "start_yardline_100", "half", "start_half_seconds", "score_diff", "result", "seconds"])
            out["log"] = log.assign(game_id=games[game[log.run.astype(int)]], sim=log.run.astype(int) % n).drop(columns="run")
        return out

    def _draw(self, offset, kind, diff, clock, yard, u, in_overtime) -> np.ndarray:
        score = SCORE_BIN[np.clip(diff, -100, 100) + 100]
        k = np.clip(np.searchsorted(CLOCKS, clock, side="right") - 1, 0, len(CLOCKS) - 2)
        w = ((clock - CLOCKS[k]) / (CLOCKS[k + 1] - CLOCKS[k])).astype("float32")[:, None]
        logit = self.grid[kind, score, k, yard - 1] * (1 - w) + self.grid[kind, score, k + 1, yard - 1] * w + offset
        last = (clock <= LAST_PLAY) & ~in_overtime
        logit[last] = self.last_play[np.minimum(kind[last], 1), _late_yards(yard[last])]
        logit[(kind == 1) & ~in_overtime & (diff > 0) & (clock <= KNEEL), END] = 100
        p = np.exp(logit - logit.max(axis=1, keepdims=True))
        total = np.cumsum(p, axis=1)
        return np.minimum((total < (u * total[:, -1])[:, None]).sum(axis=1), len(RESULTS) - 1)

    def _try(self, lead, late, u_choice, u_good) -> np.ndarray:
        two = u_choice < self.go_for_two[late.astype(int), np.clip(lead, -30, 30) + 30]
        return np.where(two, 2 * (u_good < self.two_good), u_good < self.one_good).astype(int)

    def _kick(self, m, game, kicker, kind, u, dev):
        """Start yard line, team with the ball, seconds used, and whether the kickoff was returned for a touchdown."""
        sizes = np.array([len(k["start"]) for k in self.kicks])
        at = np.concatenate([[0], np.cumsum(sizes)[:-1]])[kind] + np.minimum((u * sizes[kind]).astype(int), sizes[kind] - 1)
        k = {c: np.concatenate([x[c] for x in self.kicks])[at] for c in self.kicks[0]}
        rating = dev["return_yards_over_avg"][2 * game + 1 - kicker]
        gain = self.effects["return"] * rating * ~(k["touchback"] | k["kept"] | k["returned_td"])
        return (np.clip(np.round(k["start"] + gain), 1, 99).astype(int), np.where(k["kept"], kicker, 1 - kicker),
                k["seconds"], k["returned_td"])


# ---------------------------------------------------------------- scoring

START_BINS = [0, 59, 74, 79, 89, 94, 99]
START_LABELS = ["1-59", "60-74", "75-79", "80-89", "90-94", "95-99"]


def no_fakes(df: pd.DataFrame) -> pd.DataFrame:
    """Every accuracy figure passes through here: fake games may train a model, never score one."""
    if "synthetic" in df or df.game_id.str.startswith("FAKE_").any():
        raise ValueError("fake games in an accuracy figure")
    return df


def fit_seasons(history: dict, seasons) -> dict:
    """{season: simulator fitted on the seasons before it}."""
    return {season: Simulator(history, season) for season in seasons}


def simulate_seasons(sims: dict, matchups: pd.DataFrame, settings: dict, n: int, seed: int = 0):
    """One row per game (simulated win chance, points and spreads) and drive results by start and season."""
    rows, results = [], {}
    for season, sim in sims.items():
        m = matchups[matchups.season == season].reset_index(drop=True)
        out = sim.play(m, settings, n, seed)
        home, away = out["points"][..., 0], out["points"][..., 1]
        wins, losses = (home > away).sum(axis=1), (home < away).sum(axis=1)
        rows.append(pd.DataFrame({
            "game_id": m.game_id[::2].to_numpy(), "season": season, "p_sim": (wins + 0.5) / (wins + losses + 1),
            "tie": (home == away).mean(axis=1), "sim_home": home.mean(axis=1), "sim_away": away.mean(axis=1),
            "sim_margin_sd": (home - away).std(axis=1), "sim_total_sd": (home + away).std(axis=1),
            "sim_drives": out["drives"].mean(axis=1)}))
        results[season] = out["results"].sum(axis=0)
    return pd.concat(rows, ignore_index=True), results


def score(played: pd.DataFrame, results: dict, drives: pd.DataFrame, fake: bool = False) -> dict:
    """Error of the simulated seasons against what happened. `played` has simulated and actual columns.
    fake=True is only for the recovery test in src/synthetic.py."""
    if not fake:
        no_fakes(played)
    decided = played[played.home_score != played.away_score]
    actual = drives[drives.season.isin(list(results))].result.value_counts(normalize=True).reindex(RESULTS, fill_value=0)
    counts = sum(results.values()).sum(axis=0)
    gap = 100 * (counts / counts.sum() - actual.to_numpy())
    margin, sim_margin = played.home_score - played.away_score, played.sim_home - played.sim_away
    out = {"log_loss": metrics((decided.home_score > decided.away_score).to_numpy(int), decided.p_sim.to_numpy())["log_loss"],
           "points_gap": float((played.sim_home + played.sim_away - played.home_score - played.away_score).mean() / 2),
           "margin_gap": float((sim_margin - margin).mean()),
           "result_gap": float(np.abs(gap).mean()),
           "slope": float(np.polyfit(sim_margin, margin, 1)[0]),
           "extra_variance": float(((margin - sim_margin - (margin - sim_margin).mean()) ** 2 - played.sim_margin_sd ** 2).mean()),
           "home_ratio": float(margin.mean() / sim_margin.mean()), "fg_gap": float(gap[FG])}
    # One number to choose a round by: a point of scoring, margin or drive share weighs as much as 0.01 of log loss.
    out["error"] = out["log_loss"] + 0.01 * (abs(out["points_gap"]) + abs(out["margin_gap"]) + out["result_gap"])
    return out


def adjust(settings: dict, e: dict) -> dict:
    """Move each setting against the error it controls; half steps where the estimate is noisy."""
    return {"td": settings["td"] - e["points_gap"] / 9,  # one unit of log-odds is worth about 9 points a team
            "fg": settings["fg"] - e["fg_gap"] / 100 / (0.14 * 0.86),  # from percentage points to log-odds
            "strength": settings["strength"] * float(np.clip(e["slope"], 0.5, 2) ** 0.5),
            "home": settings["home"] * float(np.clip(e["home_ratio"], 0.5, 2) ** 0.5),
            # One unit of noise is worth about 11 points a team, so about 240 of margin variance.
            "noise": float(np.sqrt(max(0, settings["noise"] ** 2 + 0.5 * e["extra_variance"] / 240)))}


def run_rounds(sims: dict, matchups, games, drives, adjust_on, check_on, start: dict, n: int = ROUND_SIMS,
               fake: bool = False) -> dict:
    """Simulate, measure the error on adjust_on, adjust, repeat. The error on check_on never drives an
    adjustment; it ends the search when it stops improving and picks the round to keep (0 = start)."""
    finals = games[["game_id", "home_score", "away_score"]]
    settings, rounds = dict(start), []
    print(f"Adjusting on {adjust_on[0]}-{adjust_on[-1]}, choosing the round on {check_on[0]}-{check_on[-1]}")
    for number in range(MAX_ROUNDS + 1):
        row = {"round": number, "settings": settings}
        for label, seasons in (("adjust", adjust_on), ("check", check_on)):
            played, results = simulate_seasons({s: sims[s] for s in seasons}, matchups, settings, n)
            row[label] = score(played.merge(finals, on="game_id"), results, drives, fake)
        rounds.append(row)
        print(f"round {number:2d}  " + "  ".join(f"{k} {v:.3f}" for k, v in settings.items()))
        for label in ("adjust", "check"):
            print(f"   {label:6s} " + "  ".join(f"{k} {row[label][k]:.4f}" for k in (
                "error", "log_loss", "points_gap", "margin_gap", "result_gap")))
        # Stop after two rounds in a row without a better check error: one can be simulation noise.
        if number - min(rounds, key=lambda r: r["check"]["error"])["round"] >= 2:
            break
        settings = adjust(settings, row["adjust"])
    best = min(rounds, key=lambda r: r["check"]["error"])
    print(f"Kept round {best['round']}: check error {best['check']['error']:.4f}, "
          f"was {rounds[0]['check']['error']:.4f} with the starting settings")
    return {"best": best, "rounds": rounds}


def current_model(games: pd.DataFrame) -> pd.DataFrame:
    """The current model's out-of-sample home win chance; live predictions for the season in progress."""
    oos = pd.read_parquet(PROCESSED_DIR / "oos_predictions.parquet", columns=["game_id", "p_home"])
    live = pd.read_csv(ROOT / "reports" / "live_tracking.csv", usecols=["game_id", "p_logistic"])
    live = live[~live.game_id.isin(oos.game_id)].rename(columns={"p_logistic": "p_home"})
    return games.merge(pd.concat([oos, live]).rename(columns={"p_home": "p_current"}), on="game_id")


def comparable(played: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Decided games with a Vegas line: outcome and the simulator's, current model's and Vegas's chances."""
    from src.evaluate import baseline_predictions
    d = games[games.home_win.notna() & (games.home_score != games.away_score)]
    d = current_model(d.merge(baseline_predictions(d)[["game_id", "p_vegas"]], on="game_id"))
    d = d[["game_id", "season", "home_win", "p_current", "p_vegas"]].merge(played[["game_id", "p_sim"]], on="game_id")
    return no_fakes(d.dropna())


def blend(d: pd.DataFrame, weight: float) -> np.ndarray:
    """weight on the simulator's log-odds, the rest on the current model's."""
    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    return 1 / (1 + np.exp(-weight * logit(d.p_sim) - (1 - weight) * logit(d.p_current)))


def best_weight(d: pd.DataFrame) -> float:
    grid = np.linspace(0, 1, 101)
    return float(grid[np.argmin([metrics(d.home_win.to_numpy(), blend(d, w).to_numpy())["log_loss"] for w in grid])])


def comparison_table(d: pd.DataFrame, weight: float) -> pd.DataFrame:
    """Accuracy, log loss and Brier score, with 95% game-level bootstrap intervals on the change from the current model."""
    y = d.home_win.to_numpy(float)
    columns = {"current model": d.p_current, "simulator": d.p_sim, f"blend ({weight:.2f} simulator)": blend(d, weight),
               "Vegas": d.p_vegas}
    per_game = {k: np.column_stack([(p > 0.5) == (y == 1), -np.log(np.where(y == 1, p, 1 - p).clip(1e-6)), (p - y) ** 2])
                for k, p in columns.items()}
    draws = np.random.default_rng(0).integers(0, len(d), (4000, len(d)))
    rows = {}
    for k, v in per_game.items():
        change = v.astype(float) - per_game["current model"]
        low, high = np.percentile([change[i].mean(axis=0) for i in draws], [2.5, 97.5], axis=0)
        rows[k] = {**dict(zip(["accuracy", "log_loss", "brier"], v.mean(axis=0).round(4)))}
        for i, name in enumerate(["accuracy", "log_loss", "brier"]):
            rows[k][f"change in {name}"] = "" if k == "current model" else f"{change[:, i].mean():+.4f} [{low[i]:+.4f}, {high[i]:+.4f}]"
    return pd.DataFrame(rows).T.assign(games=len(d))


def replay_tables(played: pd.DataFrame, results: dict, drives: pd.DataFrame) -> None:
    """Print simulated vs actual."""
    no_fakes(played)
    drives = drives[drives.season.isin(list(results))]
    decided = played[played.home_score != played.away_score]
    favored = pd.cut(decided.p_sim, np.arange(0, 1.01, 0.1))
    won = (decided.home_score > decided.away_score).groupby(favored, observed=True)
    print("\nHome win rate by simulated chance\n" + pd.DataFrame({
        "simulated": decided.p_sim.groupby(favored, observed=True).mean(), "actual": won.mean(),
        "std_error": won.sem(), "games": won.size()}).round(3).to_string())
    margin, total = played.home_score - played.away_score, played.home_score + played.away_score
    sim_margin, sim_total = played.sim_home - played.sim_away, played.sim_home + played.sim_away
    print("\nPer game\n" + pd.DataFrame({
        "home points": [played.sim_home.mean(), played.home_score.mean()],
        "away points": [played.sim_away.mean(), played.away_score.mean()],
        "total": [sim_total.mean(), total.mean()], "home margin": [sim_margin.mean(), margin.mean()],
        # Spread over all simulated games: within each game plus between games.
        "margin std dev": [np.sqrt((played.sim_margin_sd ** 2).mean() + sim_margin.var()), margin.std()],
        "total std dev": [np.sqrt((played.sim_total_sd ** 2).mean() + sim_total.var()), total.std()],
        "drives": [played.sim_drives.mean(), len(drives) / drives.game_id.nunique()],
        "ties %": [100 * played.tie.mean(), 100 * (margin == 0).mean()]}, ["simulated", "actual"]).round(2).T.to_string())
    counts = sum(results.values())
    print("\nDrive results, %\n" + pd.DataFrame({
        "simulated": 100 * counts.sum(axis=0) / counts.sum(),
        "actual": 100 * drives.result.value_counts(normalize=True).reindex(RESULTS)}, RESULTS).round(2).to_string())
    where = pd.cut(pd.Series(range(100)), START_BINS, labels=START_LABELS)
    by = pd.DataFrame(counts, columns=RESULTS).groupby(where, observed=True).sum()
    start = pd.cut(drives.start_yardline_100, START_BINS, labels=START_LABELS)
    scores = 100 * by[["Touchdown", "Field goal"]].sum(axis=1) / by.sum(axis=1)
    actual = 100 * drives.result.isin(["Touchdown", "Field goal"]).groupby(start, observed=True).mean()
    print("\nBy starting yards to go: % ending in a touchdown or field goal, and share of all drives\n" + pd.DataFrame({
        "scores simulated": scores, "scores actual": actual, "gap": scores - actual,
        "starts simulated": 100 * by.sum(axis=1) / counts.sum(),
        "starts actual": 100 * start.value_counts(normalize=True)}).reindex(START_LABELS).round(2).to_string())


# ---------------------------------------------------------------- yearly update

def load_params() -> dict:
    return json.loads(PARAMS_PATH.read_text())


def split_seasons(through: int):
    """The latest finished seasons choose the round; up to four before them drive the adjustments."""
    check = list(range(max(FIRST_TEST_SEASON + 1, through - CHECK_SEASONS + 1), through + 1))
    return list(range(max(FIRST_TEST_SEASON, check[0] - ADJUST_SEASONS), check[0])), check


def update(through: int, start: dict, history: dict = None, sims: dict = None, n: int = ROUND_SIMS) -> dict:
    """The yearly update as of the end of season `through`, using nothing later."""
    history = _before(history or build_history(range(TRAIN_START, through + 1)), through + 1)
    adjust_on, check_on = split_seasons(through)
    seasons = adjust_on + check_on
    sims = sims or fit_seasons(history, seasons)
    out = run_rounds(sims, real_matchups(seasons), load_games(seasons), history["drives"], adjust_on, check_on, start, n)
    return {**out, "adjust_on": adjust_on, "check_on": check_on, "sims": sims, "history": history}


def save_simulator(history: dict, through: int, settings: dict) -> None:
    joblib.dump({"simulator": Simulator(history, through + 1), "settings": settings}, MODEL_PATH, compress=3)
    print(f"Saved {MODEL_PATH} for season {through + 1}, fitted on {TRAIN_START}-{through}")


def starting_settings(through: int) -> dict:
    """Last update's settings; the same start again if this update is repeated; never settings from later seasons."""
    saved = load_params() if PARAMS_PATH.exists() else {"trained_through": through + 1}
    if saved["trained_through"] == through:
        return saved["previous_settings"]
    return saved["settings"] if saved["trained_through"] < through else DEFAULTS


def train(through: int) -> None:
    start = starting_settings(through)
    print(f"Yearly update through {through}, starting from {start}")
    u = update(through, start)
    seasons = u["adjust_on"] + u["check_on"]
    best = u["best"]
    games = load_games(seasons)
    played, _ = simulate_seasons(u["sims"], real_matchups(seasons), best["settings"], 4 * ROUND_SIMS)
    errors = ("error", "log_loss", "points_gap", "margin_gap", "result_gap")
    params = {
        "settings": best["settings"], "trained_through": through, "adjusted_on": u["adjust_on"],
        "chosen_on": u["check_on"], "round_kept": best["round"],
        "blend_weight": best_weight(comparable(played, games)),
        "errors": {label: {k: r["check"][k] for k in errors} for label, r in (("starting", u["rounds"][0]), ("kept", best))},
        "previous_settings": start, "saved": str(date.today()),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__}}
    PARAMS_PATH.write_text(json.dumps(params, indent=2) + "\n")
    print(f"Blend weight on the simulator, {seasons[0]}-{seasons[-1]}: {params['blend_weight']:.2f}\nSaved {PARAMS_PATH}")
    save_simulator(u["history"], through, best["settings"])


def yearly_proof(last: int) -> None:
    """Run the update as if each of three seasons up to `last` were about to start, and score that season."""
    history = build_history(range(TRAIN_START, last + 1))
    settings, rows = DEFAULTS, []
    for season in range(last - 2, last + 1):
        print(f"\n=== As if {season} were about to start")
        settings = update(season - 1, settings, history)["best"]["settings"]
        sims, m = {season: Simulator(history, season)}, real_matchups([season])
        for label, s in (("updated", settings), ("never updated", DEFAULTS)):
            played, results = simulate_seasons(sims, m, s, 4 * ROUND_SIMS)
            e = score(played.merge(load_games([season])[["game_id", "home_score", "away_score"]], on="game_id"), results, history["drives"])
            rows.append({"season": season, "settings": label, **{k: e[k] for k in (
                "error", "log_loss", "points_gap", "margin_gap", "result_gap")}})
    t = pd.DataFrame(rows)
    print("\nScored on the season that followed each update\n" + t.round(4).to_string(index=False))
    print("\nMean of the three seasons\n" + t.assign(points_gap=t.points_gap.abs(), margin_gap=t.margin_gap.abs())
          .groupby("settings").mean().drop(columns="season").round(4).to_string())


def replay() -> None:
    """Simulated vs actual, and simulator vs current model vs Vegas, on the seasons the settings came from."""
    params = load_params()
    adjust_on, check_on = params["adjusted_on"], params["chosen_on"]
    seasons = adjust_on + check_on
    history = build_history(range(TRAIN_START, seasons[-1] + 1))
    games = load_games(seasons)
    played, results = simulate_seasons(fit_seasons(history, seasons), real_matchups(seasons), params["settings"], 4 * ROUND_SIMS)
    played = played.merge(games[["game_id", "home_score", "away_score"]], on="game_id")
    print(f"{seasons[0]}-{seasons[-1]}, {len(played):,} games, each season simulated by a model fitted on earlier ones")
    replay_tables(played, results, history["drives"])
    d = comparable(played, games)
    early = d[d.season.isin(adjust_on)]
    weight = best_weight(early)
    span = f"{adjust_on[0]}-{adjust_on[-1]}"
    print("\nWin predictions, games with a Vegas line; [95% interval] on the change from the current model")
    for label, part, w in ((f"{span} (blend weight chosen here)", early, weight),
                           (f"{check_on[0]}-{check_on[-1]} (weight from {span})", d[d.season.isin(check_on)], weight),
                           (f"All, final weight {best_weight(d):.2f} chosen on all", d, best_weight(d))):
        print(f"\n{label}\n" + comparison_table(part, w).to_string())


def prediction_source(d: pd.DataFrame) -> pd.Series:
    """How each current-model prediction was made: live = saved before kickoff, backfill = filled in later."""
    source = pd.read_csv(ROOT / "reports" / "live_tracking.csv").set_index("game_id").source
    return d.game_id.map(source).fillna("walk-forward")


def final_test(seasons) -> None:
    """Score frozen settings. The season in progress is reported on its own. Every game's prediction is saved,
    so more tables never need a second run."""
    params = load_params()
    if params["trained_through"] >= min(seasons):
        print(f"WARNING: settings were trained through {params['trained_through']}, so this is not a clean test")
    history = build_history(range(TRAIN_START, min(max(seasons), CURRENT_SEASON - 1) + 1))
    for part in ([s for s in seasons if s < CURRENT_SEASON], [s for s in seasons if s >= CURRENT_SEASON]):
        if not part:
            continue
        games = load_games(part)
        played, _ = simulate_seasons(fit_seasons(history, part), real_matchups(part), params["settings"], N_SIMS)
        d = comparable(played, games)
        d["source"] = prediction_source(d) if part[0] >= CURRENT_SEASON else "walk-forward"
        d.merge(played.drop(columns=["season", "p_sim"]), on="game_id").merge(
            games[["game_id", "home_score", "away_score"]], on="game_id").to_parquet(
            PROCESSED_DIR / f"final_test_{part[0]}_{part[-1]}.parquet", index=False)
        for source, rows in d.groupby("source"):
            print(f"\n{part[0]}-{part[-1]}, {source} predictions\n"
                  + comparison_table(rows, params["blend_weight"]).to_string())


# ---------------------------------------------------------------- one game

OFF, DEF = "offense_off_", "defense_def_"
GROUPS = {
    "Quarterback": ["offense_qb_epa"],
    "Passing": [OFF + c for c in ("pass_epa", "sack_rate", "explosive_rate", "pass_rate_neutral")],
    "Rushing": [OFF + "rush_epa"],
    "Defense": [c for c in TEAM_COLUMNS if c.startswith(DEF)] + ["defense_points_against"],
    "Turnovers": [OFF + "turnovers", DEF + "turnovers"],
    "Third downs": [OFF + "third_rate", DEF + "third_rate"],
    "Red zone": [OFF + "rz_td_rate", DEF + "rz_td_rate"],
    "Penalties": [OFF + "penalty_yards", DEF + "penalty_yards"],
    "Time of possession": ["possession_seconds_per_game"],
    "Punting": ["punt_yards_over_avg"], "Kicking": ["fg_over_avg"], "Returns": ["return_yards_over_avg"],
    "Injuries": ["offense_skill_missing", "defense_def_missing"],
    "Rest days": ["rest_diff"], "Home field (neutral site)": ["is_home"],
    "Weather (calm and indoors)": ["wind_mph", "precip_mm", "temp_f", "indoor"],
    "Also: pace": ["seconds_per_play"], "Also: fourth-down choices": ["fourth_down_go_over_expected"],
    "Also: Elo, points, overall efficiency": ["offense_elo_pre", "defense_elo_pre", "offense_points_for",
                                              OFF + "epa_neutral", OFF + "success_rate"]}
NEUTRAL = {"rest_diff": 0, "is_home": 0, "wind_mph": 0, "precip_mm": 0, "temp_f": 70, "indoor": 1}


def neutralize(m: pd.DataFrame, columns) -> pd.DataFrame:
    """Set a group to league average (or its neutral value) for both teams; None if the simulator does not use it."""
    used = [c for c in columns if c in NEUTRAL or c in AVERAGED]
    return m.assign(**{c: NEUTRAL.get(c, m.get(f"avg_{c}")) for c in used}) if used else None


def home_win_chance(points) -> float:
    margin = points[..., 0] - points[..., 1]
    return float((margin > 0).sum() / max((margin != 0).sum(), 1))


def show_game(game_id: str, n: int = N_SIMS, seed: int = 0) -> None:
    m = real_matchups([int(game_id[:4])])
    m = m[m.game_id == game_id].reset_index(drop=True)
    if m.empty:
        raise SystemExit(f"{game_id} is not in games_features.parquet")
    bundle = joblib.load(MODEL_PATH)
    sim, settings = bundle["simulator"], bundle["settings"]
    if sim.season != m.season[0]:
        raise SystemExit(f"The saved simulator is for season {sim.season}; run: "
                         f"python -m src.simulate --fit --through {m.season[0] - 1}")
    home, away = m.team
    out = sim.play(m, settings, n, seed)
    points = out["points"][0]
    margin, total = points[:, 0] - points[:, 1], points.sum(axis=1)
    p = home_win_chance(points)
    error = np.sqrt(p * (1 - p) / n)
    print(f"{away} at {home}, {game_id}: {n:,} simulated games, fitted on {TRAIN_START}-{sim.trained_through}")
    print(f"Win chance: {home} {p:.1%}, {away} {1 - p:.1%} (simulation error {error:.1%}); ties {np.mean(margin == 0):.2%}")
    print(f"Average score: {home} {points[:, 0].mean():.1f}, {away} {points[:, 1].mean():.1f}")
    top = pd.Series([f"{home} {h}, {away} {a}" for h, a in points]).value_counts(normalize=True).head(8)
    print("\nMost common scores\n" + "\n".join(f"  {k:18s} {v:.2%}" for k, v in top.items()))
    print("\nSpread of results\n" + pd.DataFrame({f"{home} margin": margin, "total points": total}).describe(
        percentiles=[.05, .25, .5, .75, .95]).drop("count").round(1).T.to_string())
    print("\nTime with the ball, minutes (from first snap to the next drive's first snap)")
    for i, team in enumerate((home, away)):
        t = out["possession"][0, :, i] / 60
        print(f"  {team} {t.mean():.1f} on average, middle 80% of games {np.percentile(t, 10):.1f} to {np.percentile(t, 90):.1f}")
    where = pd.cut(pd.Series(range(100)), [0, 20, 40, 50, 60, 74, 79, 89, 99], labels=[
        "opp 1-20", "opp 21-40", "opp 41-50", "own 40-49", "own 26-39", "own 21-25", "own 11-20", "own 1-10"])
    for i, team in enumerate((home, away)):
        t = pd.DataFrame(out["results"][i], columns=RESULTS).groupby(where, observed=True).sum()
        share = (100 * t.div(t.sum(axis=1).clip(lower=1), axis=0)).round(1)
        share.insert(0, "starts/game", (t.sum(axis=1) / n).round(2))
        print(f"\n{team} drives: starts per game by field position, and how they end (%)\n" + share.to_string())
    print(f"\nChange in {home}'s win chance when a group is set to league average for both teams, same random numbers.")
    print("Overlapping stats share credit, so these effects do not add up.")
    wins = (margin > 0) + 0.5 * (margin == 0)
    for name, columns in GROUPS.items():
        changed = neutralize(m, columns)
        if changed is None:
            print(f"  {name:38s} not used")
            continue
        other = sim.play(changed, settings, n, seed)["points"][0]
        other_margin = other[:, 0] - other[:, 1]
        paired = (other_margin > 0) + 0.5 * (other_margin == 0) - wins
        print(f"  {name:38s} {100 * (home_win_chance(other) - p):+5.1f} points (std error {100 * paired.std() / np.sqrt(n):.1f})")


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game", nargs="?", help="e.g. 2026_12_SEA_SF")
    ap.add_argument("--train", action="store_true", help="yearly update: rounds, settings, fit, save")
    ap.add_argument("--fit", action="store_true", help="refit the saved simulator, keeping the saved settings")
    ap.add_argument("--through", type=int, default=CURRENT_SEASON - 1, help="last finished season to use")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--yearly-proof", action="store_true")
    ap.add_argument("--final-test", nargs="*", type=int, metavar="SEASON", help="default: 2019 to the current season")
    ap.add_argument("--sims", type=int, default=N_SIMS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.train:
        train(args.through)
    elif args.fit:
        save_simulator(build_history(range(TRAIN_START, args.through + 1)), args.through, load_params()["settings"])
    elif args.replay:
        replay()
    elif args.yearly_proof:
        yearly_proof(load_params()["trained_through"])
    elif args.final_test is not None:
        final_test(args.final_test or list(range(2019, CURRENT_SEASON + 1)))
    elif args.game:
        show_game(args.game, args.sims, args.seed)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
