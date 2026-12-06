"""Weekly PF observation: both outcomes when I = J = 1, and no γ̄=0.97 arm."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from algorithm_helpers import (
    EXPERIMENT_ALGORITHMS,
    FOURSC_SLOTS_PER_WEEK,
    PF_THETA_ANTIC_NAMES,
    PF_THETA_FOURSC_NAMES,
    ParticleFilterRuntime,
    WeekPacket,
    build_pf_data,
    outcome_from_packet,
)

ROOT = Path(__file__).resolve().parents[1]
VANILLA = ROOT / "env_para_vanilla"
LEGACY_NPZ = Path(__file__).resolve().parent / "fixtures" / "pf_outcome_branches_legacy.npz"

LEGACY_SEED = 11
LEGACY_J = 12
# Two weeks. I=0, J=1 uses only tilde_Y; J=0 hides both. These branches are
# unchanged by the I=1, J=1 tilde_Y reweighting.
WEEKS_I0_J1 = ((0, 1, 0.4, -0.3), (0, 1, -0.2, 0.9))
WEEKS_J0 = ((1, 0, 0.4, -0.3), (0, 0, -0.2, 0.9))


def _pf_data():
    p_m = len(PF_THETA_FOURSC_NAMES)
    p_a = len(PF_THETA_ANTIC_NAMES)
    x_four = np.zeros((2, p_m))
    x_four[:, 0] = 1.0
    x_antic = np.zeros((1, p_a))
    x_antic[:, 0] = 1.0
    return {
        "X_cumul_MY_base": None,
        "cae_all_0": 0.1,
        "X_MY_base": [x_four, x_antic],
        "cae_delta_MY": [np.zeros((2, p_m)), np.zeros((1, p_a))],
        "M_Y_obs": [np.array([0.2, -0.1]), np.array([0.5])],
        "X_Y_base": np.array([1.0, 0.1, 0.0, 0.0]),
        "cae_delta_Y": np.array([0.0, 1.0, 0.0, 0.0]),
        "X_tY_base": np.array([1.0, 0.0]),
        "cae_delta_tY": np.array([0.0, 1.0]),
    }


def _agent(J, W, rng):
    p_m = len(PF_THETA_FOURSC_NAMES)
    p_a = len(PF_THETA_ANTIC_NAMES)
    return SimpleNamespace(
        W=W,
        J=J,
        Y_1=0.15,
        nu_0_MY=[np.zeros(p_m), np.zeros(p_a)],
        Gamma_0_MY=[0.04 * np.eye(p_m), 0.04 * np.eye(p_a)],
        sigma2_MY=np.array([1.0, 1.2]),
        nu_0_Y=np.array([0.05, 0.4, 0.0, 0.0]),
        Gamma_0_Y=0.05 * np.eye(4),
        sigma2_Y=0.35,
        nu_0_tilde_Y=np.array([0.0, 0.7]),
        Gamma_0_tilde_Y=np.diag([0.25, 0.4]),
        sigma2_tilde_Y=0.3,
        update_sigma2_online=False,
        rng=rng,
    )


def run_pf_weeks(seed, weeks, J=LEGACY_J):
    """Run ``update_standard`` for ``weeks`` of ``(I_w, J_w, Y, tY)``."""
    W = len(weeks) + 1
    rng = np.random.default_rng(seed)
    agent = _agent(J, W, rng)
    dataset = SimpleNamespace(
        b_hat_hist=np.full(W, np.nan),
        b_tilde_hist=np.full(W, np.nan),
        pf_result=None,
    )
    runtime = ParticleFilterRuntime(agent, dataset, rng)
    for k, (I_w, J_w, Y, tY) in enumerate(weeks, start=1):
        packet = WeekPacket(
            k=k,
            pf_data=_pf_data(),
            Y_prev=None if Y is None else float(Y),
            tY_prev=None if tY is None else float(tY),
            J_w=J_w,
        )
        runtime.update_standard(k, packet, I_w)
    return runtime


def _snapshot(runtime):
    return {
        "y": np.array(runtime.y_hat, copy=True),
        "v": np.array(runtime.v_hat, copy=True),
        "b": np.array(runtime.b_hat_hist, copy=True),
        "bt": np.array(runtime.b_tilde_hist, copy=True),
        "ess": np.array(runtime.ess_hist, copy=True),
        "res": np.array(runtime.resampled_hist, copy=True),
    }


def test_i1_j1_passes_both_outcomes_and_tilde_y_reweights():
    packet = WeekPacket(k=1, pf_data={}, Y_prev=0.7, tY_prev=0.25, J_w=1)
    assert outcome_from_packet(packet, 1) == (1, 0.7, 0.25)

    missing = WeekPacket(k=1, pf_data={}, Y_prev=0.7, tY_prev=np.nan, J_w=1)
    j_w, y_w, t_y = outcome_from_packet(missing, 1)
    assert (j_w, y_w, t_y) == (1, 0.7, None)
    infinite = WeekPacket(k=1, pf_data={}, Y_prev=0.7, tY_prev=np.inf, J_w=1)
    assert outcome_from_packet(infinite, 1)[2] is None

    # Unchanged branches.
    assert outcome_from_packet(packet, 0) == (1, None, 0.25)
    hidden = WeekPacket(k=1, pf_data={}, Y_prev=0.7, tY_prev=0.25, J_w=0)
    assert outcome_from_packet(hidden, 1) == (0, None, None)
    ungated = WeekPacket(k=1, pf_data={}, Y_prev=0.3, tY_prev=0.9, J_w=None)
    assert outcome_from_packet(ungated, 1) == (1, 0.3, None)

    Y = 0.7
    low = run_pf_weeks(7, [(1, 1, Y, 0.2)], J=24)
    high = run_pf_weeks(7, [(1, 1, Y, 1.0)], J=24)
    absent = run_pf_weeks(7, [(1, 1, Y, np.nan)], J=24)
    for runtime in (low, high, absent):
        assert runtime.b_hat_hist[1] == pytest.approx(Y)
        assert runtime.b_tilde_hist[1] == pytest.approx(0.0)
        assert np.all(runtime.y_hat[:, -1] == pytest.approx(Y))
    assert not low.resampled_hist[1]
    assert not high.resampled_hist[1]
    assert not np.allclose(low.v_hat, high.v_hat)
    # A non-finite tilde_Y is unobserved, so it does not match a finite one.
    assert not np.allclose(low.v_hat, absent.v_hat)


def test_i0_and_j0_match_prechange_filter():
    assert LEGACY_NPZ.is_file(), f"missing legacy snapshot {LEGACY_NPZ}"
    golden = np.load(LEGACY_NPZ)
    got_i0 = _snapshot(run_pf_weeks(LEGACY_SEED, WEEKS_I0_J1))
    got_j0 = _snapshot(run_pf_weeks(LEGACY_SEED, WEEKS_J0))
    for prefix, got in (("i0", got_i0), ("j0", got_j0)):
        for key in ("y", "v", "b", "bt", "ess"):
            assert np.allclose(
                got[key], golden[f"{prefix}_{key}"], equal_nan=True, rtol=0, atol=0,
            ), prefix + key
        assert np.array_equal(got["res"], golden[f"{prefix}_res"])


def test_build_pf_data_drops_nonfinite_cae_short():
    sim_w_prev = 3
    p_m = len(PF_THETA_FOURSC_NAMES)
    p_a = len(PF_THETA_ANTIC_NAMES)
    out = build_pf_data(
        sim_w_prev + 1,
        sim_w_prev=sim_w_prev,
        nweek=sim_w_prev + 1,
        W_days=7,
        stepCountNext4HourAll=np.zeros((sim_w_prev + 1) * FOURSC_SLOTS_PER_WEEK),
        dailyAnticipatedAffectObsAll=np.zeros((sim_w_prev + 1) * 7),
        CAE_all=np.array([0.0, 0.1, 0.2, 0.3]),
        CAE_short_all=np.array([0.0, 0.4, np.nan, 0.8]),
        wp_all=np.array([1.0, 1.0, 1.0, 0.0]),
        week_finalized=np.ones(sim_w_prev + 1, dtype=bool),
        cae_baseline=0.0,
        fourSC_row_fn=lambda _i: np.zeros(p_m),
        antic_row_fn=lambda _i: np.zeros(p_a),
        cae_row_fn=lambda _i: np.zeros(4),
    )
    # Index 1: J=1 and finite. Index 2: J=1 but NaN. Index 3: J=0.
    assert np.allclose(out["y_cumul_tY"], [0.4])
    assert np.array_equal(out["week_idx_cumul_tY"], np.array([0]))


def test_no_g097_algorithm_and_prior_files_still_load(tmp_path):
    # est_prior refuses to import unless this is set. Loading priors does not
    # read the combined tables.
    os.environ.setdefault("ADAPR_COMBINED_DIR", str(VANILLA))
    assert not any("g097" in name for name in EXPERIMENT_ALGORITHMS)
    from algorithm_helpers import EXPERIMENT_ALGORITHM_LABELS
    from experiment import _ALGORITHM_RUNNERS

    assert "rl_v8_base_g097" not in EXPERIMENT_ALGORITHM_LABELS
    assert "rl_v8_base_g097" not in _ALGORITHM_RUNNERS

    from est_prior import load_estimated_priors

    raw = json.loads((VANILLA / "rl_priors.json").read_text())
    assert "q_no_td_modify_g097" in raw
    raw["q_no_td_modify_g097"] = {"not": "a prior"}
    prior_path = tmp_path / "rl_priors.json"
    prior_path.write_text(json.dumps(raw))
    loaded = load_estimated_priors(prior_path)
    assert "q_no_td_modify_g097" not in loaded
    assert loaded["mu_0_micro"].shape[0] > 0
    assert "q_no_td_modify_g09" in loaded

    qraw = json.loads((VANILLA / "rl_q_priors.json").read_text())
    assert "q_no_td_modify_g097" in qraw
    assert np.asarray(qraw["q_no_td_modify_g09"]["mu_0"]).ndim == 1

    loo = json.loads((VANILLA / "loo_priors" / "held_out_13.json").read_text())
    loo["q_no_td_modify_g097"] = {"mu_0": "bad"}
    import experiment

    old_env = os.environ.get("USE_ESTIMATED_PRIORS")
    try:
        experiment._apply_fitted_loo_priors(loo, 13)
        assert "g097" not in experiment.variant_q_priors
        os.environ["USE_ESTIMATED_PRIORS"] = "1"
        experiment._configure_priors(VANILLA, force=True)
        assert "g097" not in experiment.variant_q_priors
        assert "g09" in experiment.variant_q_priors
    finally:
        if old_env is None:
            os.environ.pop("USE_ESTIMATED_PRIORS", None)
        else:
            os.environ["USE_ESTIMATED_PRIORS"] = old_env
        experiment._configure_priors(force=True)
