"""Pregame inputs for the drive simulator: one row per team per game.

Most columns are the home_*/away_* pregame features from features.py, reshaped.
The new ones (punting, field goals, returns, fourth-down choices) compare each play
with what was expected from its situation, then average those differences with older
plays counting less and small samples pulled to 0. Pace, time of possession and penalty
yards are rolling team averages. ol_missing counts absent linemen, like skill_missing.

Leakage rule: a row for a game on date t only uses plays before t, and the expected
curve for a season is fitted on earlier seasons only (the first season fits itself).

Usage:
    python -m src.sim_inputs      # writes data/processed/sim_inputs.parquet
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from src.config import CURRENT_SEASON, FIRST_SEASON, PROCESSED_DIR
from src.data_loader import load_pbp, load_rosters, load_snap_counts
from src.features import _rolling_pregame
from src.players import ROSTER_TEAM_MAP, load_report_outs, skill_availability
from src.tune_features import load_params

PBP_COLUMNS = [
    "game_id", "season", "game_date", "posteam", "play_type", "down", "ydstogo", "yardline_100",
    "score_differential", "half_seconds_remaining", "game_seconds_remaining", "qtr", "wp", "fixed_drive",
    "two_point_attempt", "touchback", "punt_blocked", "kick_distance", "return_yards", "field_goal_result",
    "defteam", "punter_player_id", "punter_player_name", "kicker_player_id", "kicker_player_name",
    "punt_returner_player_id", "kickoff_returner_player_id", "punt_fair_catch", "kickoff_fair_catch",
    "drive_time_of_possession", "penalty_team", "penalty_yards",
]
GAME_COLUMNS = ["game_id", "season", "week", "gameday", "neutral"]
SHARED_STATS = ["home_field", "wind_mph", "precip_mm", "temp_f", "indoor"]
TEAM_STATS = ["qb_epa", "qb_cpoe", "qb_changed", "skill_missing", "def_missing", "rest", "elo_pre"]

# stat: (who is rated, half-life in days, plays of weight given to league average).
# Chosen by squared error of each play's prediction, 2012-2018 only.
SETTINGS = {
    "punt_yards_over_avg": ("punter_id", 365, 50),
    "fg_over_avg": ("kicker_id", 365, 100),
    "return_yards_over_avg": ("team", 365, 100),
    "fourth_down_go_over_expected": ("team", 365, 100),
}
LEAGUE_HALF_LIFE = 120  # days; how fast "league average" follows rule and strategy changes

PER_GAME_STATS = ["possession_seconds_per_game", "off_penalty_yards", "def_penalty_yards"]
LINE_POSITIONS = ["T", "G", "C", "OL"]
# Passed to players.skill_availability: a regular starter counts about 0.9 in his first missed
# game, then fades as the team's own stats adapt. Participation settings chosen on 2012-2018.
OL_SETTINGS = dict(value_decay=0.9, value_season_decay=0.7, value_prior_games=0.5,
                   part_decay=0.7, part_season_decay=0.5)


def _team_rows(games: pd.DataFrame) -> pd.DataFrame:
    """games_features (one row per game) as one row per team, without the home_/away_ prefix."""
    stats = TEAM_STATS + [c[5:] for c in games.columns
                          if c.startswith(("home_off_", "home_def_")) and c[5:] not in TEAM_STATS]
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        rows = games[GAME_COLUMNS + SHARED_STATS + [f"{side}_{c}" for c in stats]].rename(
            columns={f"{side}_{c}": c for c in stats})
        rows.insert(4, "team", games[f"{side}_team"])
        rows.insert(5, "opponent", games[f"{other}_team"])
        rows.insert(6, "is_home", ((side == "home") & ~games.neutral).astype(int))
        sides.append(rows)
    out = pd.concat(sides).sort_values(["gameday", "game_id", "is_home"]).reset_index(drop=True)
    return out.astype({"neutral": int})


def _pregame_avg(log: pd.DataFrame, rows: pd.DataFrame, by: str, half_life: float, k: float) -> np.ndarray:
    """For each row, the average of log.x over the same `by` before row.gameday. A play's
    weight halves every `half_life` days; k plays at 0 are mixed in (no history gives 0)."""
    log = log.sort_values("gameday", kind="stable")
    start = pd.Timestamp(FIRST_SEASON, 1, 1)
    # Weights grow with the date instead of shrinking with age, so running sums stay valid.
    w = 2.0 ** ((log.gameday - start).dt.days / half_life)
    sums = pd.DataFrame({"gameday": log.gameday, by: log[by],
                         "wx": (w * log.x).groupby(log[by]).cumsum(), "w": w.groupby(log[by]).cumsum()})
    order = rows[["gameday", by]].reset_index(drop=True).sort_values("gameday", kind="stable")
    m = pd.merge_asof(order, sums, on="gameday", by=by, allow_exact_matches=False).set_index(order.index)
    prior = k * 2.0 ** ((m.gameday - start).dt.days / half_life)
    return (m.wx / (m.w + prior)).fillna(0.0).sort_index().to_numpy()


def _over_expected(plays: pd.DataFrame, situation) -> pd.DataFrame:
    """Replace plays.x with x minus the value expected from the `situation` columns."""
    plays = plays.reset_index(drop=True)
    expected = pd.Series(np.nan, index=plays.index)
    for season, now in plays.groupby("season"):
        past = plays[plays.season < season]
        past = now if past.empty else past
        curve = HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=8, min_samples_leaf=100,
                                              early_stopping=False)
        with threadpool_limits(1):  # more threads are slower on tables this small
            expected[now.index] = curve.fit(past[situation], past.x).predict(now[situation])
    plays["x"] -= expected
    # Zero means the current league average, even after a rule change the curve has not seen.
    plays["x"] -= _pregame_avg(plays, plays, "play_type", LEAGUE_HALF_LIFE, 0)
    return plays


def _play_logs(pbp: pd.DataFrame) -> dict:
    """{stat: one row per play, x = result minus expected}."""
    punts = pbp[pbp.play_type == "punt"].rename(columns={"punter_player_id": "punter_id"})
    punts["x"] = punts.kick_distance - punts.return_yards - 20 * punts.touchback

    fgs = pbp[pbp.play_type == "field_goal"].rename(columns={"kicker_player_id": "kicker_id"})
    fgs["x"] = (fgs.field_goal_result == "made").astype(float)

    kickoff = pbp.play_type == "kickoff"
    returned = ((kickoff & pbp.kickoff_returner_player_id.notna() & (pbp.kickoff_fair_catch != 1))
                | ((pbp.play_type == "punt") & pbp.punt_returner_player_id.notna() & (pbp.punt_fair_catch != 1)))
    returns = pbp[returned & (pbp.touchback != 1)].copy()
    kickoff = returns.play_type == "kickoff"
    returns["kickoff"] = kickoff.astype(int)
    # On kickoffs yardline_100 is the kicking team's own yard line and posteam is the receiver.
    returns["caught_at"] = np.where(kickoff, 100 - returns.yardline_100, returns.yardline_100) - returns.kick_distance
    returns["team"] = returns.posteam.where(kickoff, returns.defteam)
    returns["x"] = returns.return_yards

    fourth = pbp[(pbp.down == 4) & pbp.play_type.isin(["pass", "run", "punt", "field_goal"])].copy()
    fourth["x"] = fourth.play_type.isin(["pass", "run"]).astype(float)
    fourth["play_type"] = "fourth_down"
    fourth["team"] = fourth.posteam
    return {
        "punt_yards_over_avg": _over_expected(punts, ["yardline_100"]),
        "fg_over_avg": _over_expected(fgs, ["kick_distance"]),
        "return_yards_over_avg": _over_expected(returns, ["kickoff", "caught_at"]),
        "fourth_down_go_over_expected": _over_expected(
            fourth, ["ydstogo", "yardline_100", "score_differential", "half_seconds_remaining",
                     "game_seconds_remaining"]),
    }


def _pace(pbp: pd.DataFrame) -> pd.DataFrame:
    """Game-clock seconds from one snap to the next in the same drive, per team-game, while
    the game is close and outside the last two minutes of a half. A penalty or timeout
    (no_play) ends the gap, and gaps over a minute (long stoppages) are dropped."""
    plays = pbp[pbp.play_type.isin(["pass", "run", "punt", "field_goal", "no_play"]) & (pbp.two_point_attempt != 1)]
    drive = plays.groupby(["game_id", "fixed_drive", "posteam", "qtr"])
    seconds = plays.game_seconds_remaining - drive.game_seconds_remaining.shift(-1)
    neutral = plays.wp.between(0.2, 0.8) & (plays.half_seconds_remaining > 120) & (plays.qtr <= 4)
    counted = neutral & (plays.play_type != "no_play") & seconds.between(0, 60)
    return (seconds[counted].groupby([plays.game_id, plays.posteam]).mean()
            .rename("seconds_per_play").rename_axis(["game_id", "team"]).reset_index())


def _possession_and_penalties(pbp: pd.DataFrame) -> pd.DataFrame:
    """Seconds with the ball, and accepted penalty yards against the team with and without it."""
    snaps = pbp[pbp.down.notna() & pbp.drive_time_of_possession.notna()]
    drives = snaps.drop_duplicates(["game_id", "fixed_drive"], keep="last")
    clock = drives.drive_time_of_possession.str.split(":", expand=True).astype(int)
    possession = (clock[0] * 60 + clock[1]).groupby([drives.game_id, drives.posteam]).sum()

    def yards_against(side):
        yards = pbp.penalty_yards.where(pbp.penalty_team == pbp[side], 0).fillna(0)
        return yards.groupby([pbp.game_id, pbp[side]]).sum()

    out = pd.concat([possession, yards_against("posteam"), yards_against("defteam")], axis=1)
    return out.set_axis(PER_GAME_STATS, axis=1).rename_axis(["game_id", "team"]).reset_index()


def load_line_log() -> pd.DataFrame:
    """One row per offensive lineman per game he dressed for; value = share of offensive snaps."""
    snaps = load_snap_counts(range(FIRST_SEASON, CURRENT_SEASON + 1))
    snaps = snaps[snaps.position.isin(LINE_POSITIONS)]
    snaps = snaps.assign(team=snaps.team.replace(ROSTER_TEAM_MAP))
    return snaps[["gsis_id", "player", "position", "team", "game_id", "season", "week", "offense_pct"]].rename(
        columns={"gsis_id": "player_id", "player": "name", "position": "position_group", "offense_pct": "value"})


def line_availability(rows: pd.DataFrame, **kwargs):
    """players.skill_availability for offensive linemen. Rows before 2012 (no snap counts) get 0."""
    log = load_line_log()
    seasons = range(FIRST_SEASON, CURRENT_SEASON + 1)
    rosters = load_rosters(seasons).rename(columns={"gsis_id": "player_id"})
    rosters = rosters[rosters.player_id.isin(log.player_id)]
    rosters = rosters.assign(team=rosters.team.replace(ROSTER_TEAM_MAP))
    return skill_availability(rows, log, rosters, load_report_outs(seasons), **{**OL_SETTINGS, **kwargs})


def _last_kicker(pbp: pd.DataFrame, rows: pd.DataFrame, role: str, play_types) -> pd.DataFrame:
    """Each team's punter/kicker in its latest game before each row's date (the one with the
    most kicks in that game, so an emergency stand-in does not count)."""
    cols = [f"{role}_player_id", f"{role}_player_name"]
    kicks = pbp[pbp.play_type.isin(play_types) & pbp[cols[0]].notna()]
    used = kicks.groupby(["gameday", "posteam"] + cols).size().rename("n").reset_index()
    used = used.sort_values(["gameday", "n"], kind="stable").rename(
        columns={"posteam": "team", cols[0]: f"{role}_id", cols[1]: f"{role}_name"})
    return pd.merge_asof(rows[["gameday", "team"]], used.drop(columns="n"), on="gameday", by="team",
                         allow_exact_matches=False)[[f"{role}_id", f"{role}_name"]]


def load_plays() -> pd.DataFrame:
    pbp = load_pbp(range(FIRST_SEASON, CURRENT_SEASON + 1), columns=PBP_COLUMNS)
    pbp["gameday"] = pd.to_datetime(pbp.game_date)
    return pbp


def build_sim_inputs() -> pd.DataFrame:
    """One row per team per game, including games not played yet."""
    rows = _team_rows(pd.read_parquet(PROCESSED_DIR / "games_features.parquet"))
    pbp = load_plays()
    rows = pd.concat([rows, _last_kicker(pbp, rows, "punter", ["punt"]),
                      _last_kicker(pbp, rows, "kicker", ["field_goal", "extra_point"])], axis=1)
    for stat, log in _play_logs(pbp).items():
        by, half_life, k = SETTINGS[stat]
        rows[stat] = _pregame_avg(log, rows, by, half_life, k)

    pace = rows[["game_id", "season", "gameday", "team"]].merge(_pace(pbp), on=["game_id", "team"], how="left")
    p = load_params()
    rows["seconds_per_play"] = _rolling_pregame(pace, ["seconds_per_play"], p.decay, p.prior_games,
                                                p.carryover, p.prior_fade)
    per_game = pace[["game_id", "season", "gameday", "team"]].merge(
        _possession_and_penalties(pbp), on=["game_id", "team"], how="left")
    rows[PER_GAME_STATS] = _rolling_pregame(per_game, PER_GAME_STATS, p.decay, p.prior_games,
                                            p.carryover, p.prior_fade)
    rows["ol_missing"] = line_availability(rows)["skill_missing"]
    return rows


if __name__ == "__main__":
    out = build_sim_inputs()
    path = PROCESSED_DIR / "sim_inputs.parquet"
    out.to_parquet(path, index=False)
    print(f"Wrote {len(out):,} team-games to {path}")
