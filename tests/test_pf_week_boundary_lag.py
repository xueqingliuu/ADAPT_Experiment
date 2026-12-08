"""The PF step-count lag is cleared at the first decision time of each week."""
from pathlib import Path

import numpy as np
import pytest

import experiment
from algorithm_helpers import PF_THETA_FOURSC_NAMES

ROOT = Path(__file__).resolve().parents[1]
PARAMS = ROOT / "env_para_vanilla"
LAG = PF_THETA_FOURSC_NAMES.index("stepCountNext4HourLag1")


def _oenv():
    if not (PARAMS / "params_env_13.json").is_file():
        pytest.skip("env_para_vanilla not available")
    _cfg, _env, oenv = experiment._make_online_env(
        13, seed=3, params_dir=PARAMS, dropout_hazard_day=0.0
    )
    oenv._activity_status[:] = 0
    oenv._dropout_day_planned = -1
    oenv._reset_episode_state()
    return oenv


def test_monday_am_lag_is_zero_and_other_slots_use_previous_slot():
    oenv = _oenv()
    n = 3 * experiment.FOURSC_SLOTS_PER_WEEK
    oenv.stepCountNext4HourAll[:n] = np.linspace(0.5, 2.0, n)   # all nonzero
    per_week = experiment.FOURSC_SLOTS_PER_WEEK
    for w in range(3):
        monday_am = w * per_week
        assert oenv._pf_foursc_row(monday_am)[LAG] == 0.0
        for off in (1, 2, 11):                                   # Mon PM, Tue AM, Sat PM
            idx = monday_am + off
            assert oenv._pf_foursc_row(idx)[LAG] == pytest.approx(
                oenv.stepCountNext4HourAll[idx - 1]
            )


def test_missing_previous_slot_gives_zero():
    oenv = _oenv()
    oenv.stepCountNext4HourAll[:6] = 1.0
    oenv.stepCountNext4HourAll[2] = np.nan
    assert oenv._pf_foursc_row(3)[LAG] == 0.0


def test_prior_design_clears_monday_am_lag(monkeypatch):
    path = PARAMS / "df_fit_11week.csv"
    if not path.is_file():
        pytest.skip("fitting panel not available")
    monkeypatch.setenv("ADAPR_COMBINED_DIR", str(PARAMS))
    try:
        import est_prior as ep
    except Exception as exc:  # est_prior needs the combined-data location at import
        pytest.skip(f"est_prior not importable here: {exc}")
    df = ep.load_df_fit(path)
    uid = df["ParticipantIdentifier"].iloc[0]
    dat = df[df["ParticipantIdentifier"] == uid].sort_values(["Date", "DecisionTime"])
    X, _ = ep._build_fourSC_design(dat.reset_index(drop=True))
    X = X.reshape(-1, 12, X.shape[1])
    assert np.all(X[:, 0, ep._PF_FOURSC_LAG1_COL] == 0.0)
    assert np.any(X[:, 1:, ep._PF_FOURSC_LAG1_COL] != 0.0)
