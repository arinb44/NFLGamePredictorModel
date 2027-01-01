"""Export drive simulations for the dashboard after updating features."""
import joblib

from src.config import CURRENT_SEASON, PROCESSED_DIR, ROOT
# Models saved by python -m src.simulate reference these classes in __main__.
from src.simulate import Pool, Simulator  # noqa: F401
from src.simulate import MODEL_PATH, N_SIMS, real_matchups, simulate_seasons


def build():
    bundle = joblib.load(MODEL_PATH)
    sim = bundle["simulator"]
    if sim.season != CURRENT_SEASON:
        raise SystemExit(f"Fit the simulator for {CURRENT_SEASON} first.")
    inputs = PROCESSED_DIR / "sim_inputs.parquet"
    if not inputs.exists() or inputs.stat().st_mtime < (PROCESSED_DIR / "games_features.parquet").stat().st_mtime:
        from src.sim_inputs import build_sim_inputs
        build_sim_inputs().to_parquet(inputs, index=False)
    games = real_matchups([sim.season])
    results, _ = simulate_seasons({sim.season: sim}, games, bundle["settings"], N_SIMS)
    results = results[["game_id", "p_sim", "tie", "sim_home", "sim_away"]].copy()
    results["runs"] = N_SIMS
    results["trained_through"] = sim.trained_through
    path = ROOT / "reports" / "simulations.csv"
    tmp = path.with_suffix(".csv.tmp")
    results.to_csv(tmp, index=False, float_format="%.6f")
    tmp.replace(path)
    print(f"Saved {len(results)} matchups to {path}")


if __name__ == "__main__":
    build()
