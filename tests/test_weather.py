from unittest.mock import Mock, patch

import pandas as pd
import requests

from src.weather import update_forecasts


def refresh(events):
    start = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")
    venues = pd.DataFrame([dict(game_id="game", kickoff_utc=start, indoor=0, venue="TB")])
    saved = pd.DataFrame([dict(game_id="game", temp_f=55.)])
    success = Mock(status_code=200)
    success.json.return_value = {"hourly": {
        "time": pd.date_range(start, periods=4, freq="h"),
        "temperature_2m": [70., 72., 74., 76.],
        "wind_speed_10m": [5.] * 4, "precipitation": [0.] * 4}}
    with patch("src.weather.requests.get", side_effect=[*events, success]) as get, \
         patch("src.weather.time.sleep") as sleep:
        result = update_forecasts(venues, saved)
    return result.temp_f.item(), get.call_count, [c.args[0] for c in sleep.call_args_list]


def error(code):
    response = requests.Response()
    response.status_code = code
    return response


def test_recovers_after_transient_failures():
    assert refresh([requests.ReadTimeout(), requests.ConnectionError(), error(503)]) == (73., 4, [1, 2, 4])


def test_fallback_after_four_attempts():
    assert refresh([requests.ReadTimeout()] * 4) == (55., 4, [1, 2, 4])


def test_rate_limit_and_permanent_failure():
    limited = error(429)
    limited.headers["Retry-After"] = "8"
    assert refresh([limited]) == (73., 2, [8])
    assert refresh([error(400)]) == (55., 1, [])


def test_retries_incomplete_forecast():
    incomplete = Mock(status_code=200)
    incomplete.json.return_value = {"hourly": {
        "time": [], "temperature_2m": [], "wind_speed_10m": [], "precipitation": []}}
    assert refresh([incomplete]) == (73., 2, [1])
