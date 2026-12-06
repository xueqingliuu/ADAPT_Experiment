"""Warm-start policy implied by the RLSVI Q prior, and how it varies with state.

Before a participant contributes any data, RLSVI's posterior is the prior
beta ~ N(mu_0, Sigma_0). With Q(s, a) = phi(s, a)' beta, the advantage of
sending is Delta(s) = psi(s)' beta with psi(s) = phi(s, 1) - phi(s, 0), so

    Delta(s) ~ N(psi' mu_0, psi' Sigma_0 psi)
    pi_warm(s) = clip( P(Delta(s) > 0), eps, 1 - eps )
               = clip( Phi( psi' mu_0 / sqrt(psi' Sigma_0 psi) ), eps, 1 - eps ).

This is the probability that a posterior (here: prior) draw prefers sending,
which is what the ensemble vote of ``ensemble_action_prob`` estimates.

States are the agent-visible states at every Monday-Saturday decision time of
the MRT fitting panel (same construction as the priors, ``est_prior``).

"How long the prior matters": with n weeks of a participant's data collected
under random sending, the posterior covariance is approximately
(Sigma_0^{-1} + n I_week)^{-1}, I_week = (1/sigma2) sum over the week's 12
decision rows of E[phi phi']. The prior's remaining share of the uncertainty
about Delta(s) is r_n(s) = psi' Sigma_n psi / psi' Sigma_0 psi.

Usage::

    python analysis/warm_start_policy.py --params-dir env_para_vanilla \
        --prior q_no_td_modify_g09 --out docs/warm_start_<date>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

import est_prior as ep
from algorithm_helpers import EPSILON_0, build_phi_action

STATE_LABELS = {
    "E_w": "Perceived utility $\\hat e_w$",
    "b_hat": "Last week's CAE $\\hat b_w$",
    "yesterday_steps": "Yesterday's steps (z)",
    "prior2h_steps": "Prior 2-hour steps (z)",
    "active7": "7-day self-reported active fraction",
    "burden": "Recent burden (z)",
    "interact7": "7-day interaction fraction",
}
C_ORDER = ["yesterday_steps", "prior2h_steps", "active7", "burden", "interact7"]


def load_prior(params_dir: Path, key: str):
    d = json.loads((params_dir / "rl_q_priors.json").read_text())
    q = d[key]
    return (
        np.asarray(q["mu_0"], float),
        np.asarray(q["Sigma_0"], float),
        float(q["sigma2"]),
        list(q["feature_names"]),
    )


def phi(td, k, idx, action, b_tilde=0.0, override=None):
    """``est_prior._phi_action`` with optional b_tilde and state overrides."""
    d, t = idx // 2, idx % 2
    state = ep._slot_state(td, k, idx)
    b_hat = float(td["b_hat_slot"][k, idx])
    if override:
        state = dict(state)
        C = np.array(state["C"], float)
        for name, val in override.items():
            if name == "E_w":
                state["E_w"] = float(val)
            elif name == "b_hat":
                b_hat = float(val)
            elif name in C_ORDER:
                C[C_ORDER.index(name)] = float(val)
        state["C"] = C
    return build_phi_action(
        b_hat=b_hat, b_tilde=float(b_tilde), state=state, d=d, t=t, action=int(action)
    )


def collect_states(df_fit: pd.DataFrame):
    rows, tds = [], {}
    for uid, dat in df_fit.groupby("ParticipantIdentifier", sort=False):
        dat = dat.sort_values(["Date", "DecisionTime"]).reset_index(drop=True)
        td = ep._user_weekly_tensors(dat)
        tds[uid] = td
        for k in range(td["n_w"]):
            for idx in range(ep.N_RL_SLOTS_WEEK):
                C = td["C_slot"][k, idx]
                rows.append({
                    "uid": uid, "week": k, "idx": idx,
                    "day": idx // 2, "pm": idx % 2,
                    "E_w": td["E_w_slot"][k, idx], "b_hat": td["b_hat_slot"][k, idx],
                    **{n: C[j] for j, n in enumerate(C_ORDER)},
                })
    return pd.DataFrame(rows), tds


def policy(psi, mu, Sigma, eps=EPSILON_0):
    m = psi @ mu
    v = np.einsum("...i,ij,...j->...", psi, Sigma, psi)
    raw = norm.cdf(m / np.sqrt(v))
    return np.clip(raw, eps, 1 - eps), raw, m, np.sqrt(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params-dir", default="env_para_vanilla")
    ap.add_argument("--prior", default="q_no_td_modify_g09")
    ap.add_argument("--out", default="docs/warm_start")
    args = ap.parse_args()
    params_dir = Path(args.params_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mu, Sigma, sigma2, names = load_prior(params_dir, args.prior)
    # Same participants as the Q prior: those with observed CAE. For the
    # others, last week's CAE (b_hat) would be an imputed constant.
    df_fit = ep._cae_users(ep.load_df_fit(params_dir / "df_fit_11week.csv"))
    S, tds = collect_states(df_fit)
    n_users = S["uid"].nunique()

    def psi_for(row, b_tilde=0.0, override=None):
        td = tds[row.uid]
        k, idx = int(row.week), int(row.idx)
        return (phi(td, k, idx, 1, b_tilde, override)
                - phi(td, k, idx, 0, b_tilde, override))

    Psi = np.vstack([psi_for(r) for r in S.itertuples()])
    S["pi"], S["pi_raw"], S["m"], S["sd"] = policy(Psi, mu, Sigma)
    S.to_csv(out / "warm_start_states.csv", index=False)

    adv = [i for i, n in enumerate(names) if n.startswith("A")]
    summary = {
        "prior": args.prior, "params_dir": str(params_dir), "sigma2": sigma2,
        "n_users": int(n_users), "n_decisions": int(len(S)), "epsilon_0": EPSILON_0,
        "pi_quantiles": {q: float(S["pi"].quantile(q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
        "share_at_clip": float(((S["pi"] <= EPSILON_0 + 1e-12) | (S["pi"] >= 1 - EPSILON_0 - 1e-12)).mean()),
        "advantage": {names[i]: {"mean": float(mu[i]), "sd": float(np.sqrt(Sigma[i, i]))} for i in adv},
    }

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})

    # 1. Advantage coefficients.
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    show = [i for i in adv if names[i] != "A*b_tilde"]
    y = np.arange(len(show))
    ax.errorbar(mu[show], y, xerr=1.96 * np.sqrt(np.diag(Sigma)[show]), fmt="o", color="C0", capsize=3)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(y, [names[i].replace("A*", "A × ") for i in show])
    ax.invert_yaxis()
    ax.set_xlabel("Prior mean ± 1.96 SD (Q scale)")
    ax.set_title("Prior on the advantage of sending\n(A × b_tilde: mean 0, SD 1, not shown)")
    fig.tight_layout(); fig.savefig(out / "fig1_advantage_coefficients.png", dpi=200); plt.close(fig)

    # 2. Distribution of the warm-start probability.
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0))
    axs[0].hist(S["pi"], bins=np.linspace(0.3, 0.7, 41), color="C0")
    axs[0].set_xlabel("Warm-start P(send)"); axs[0].set_ylabel("MRT decision times")
    axs[0].set_title(f"All decision times (n={len(S)}, {n_users} participants)")
    z = S["m"] / S["sd"]
    axs[1].hist(z, bins=41, color="C1")
    axs[1].set_xlabel("Prior mean / prior SD of the advantage")
    axs[1].set_title("Signal-to-noise of the prior advantage")
    fig.tight_layout(); fig.savefig(out / "fig2_policy_distribution.png", dpi=200); plt.close(fig)

    # 3. One-at-a-time dependence (others at a typical state).
    typical = S.iloc[(S[list(STATE_LABELS)] - S[list(STATE_LABELS)].median()).abs().sum(axis=1).argmin()]
    fig, axs = plt.subplots(2, 4, figsize=(10, 4.8))
    for ax, var in zip(axs.flat, STATE_LABELS):
        lo, hi = S[var].quantile([0.02, 0.98])
        grid = np.linspace(lo, hi, 41)
        P = np.vstack([psi_for(typical, override={var: g}) for g in grid])
        pi_g = policy(P, mu, Sigma)[0]
        ax.scatter(S[var], S["pi"], s=2, alpha=0.08, color="grey", rasterized=True)
        ax.plot(grid, pi_g, color="C3", lw=2)
        ax.set_xlabel(STATE_LABELS[var]); ax.set_ylim(0.3, 0.7)
        ax.axhline(0.5, color="k", lw=0.5, ls=":")
    ax = axs.flat[-1]
    cells = S.groupby(["day", "pm"])["pi"].median().unstack()
    for pm, lab in ((0, "AM"), (1, "PM")):
        ax.plot(range(6), cells[pm].values, marker="o", label=lab)
    ax.set_xticks(range(6), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
    ax.set_ylim(0.3, 0.7); ax.axhline(0.5, color="k", lw=0.5, ls=":")
    ax.legend(); ax.set_xlabel("Day / time (median over states)")
    for a in axs[:, 0]:
        a.set_ylabel("Warm-start P(send)")
    fig.suptitle("Red: one variable varied, others at a typical MRT state; grey: all MRT decision times")
    fig.tight_layout(); fig.savefig(out / "fig3_one_at_a_time.png", dpi=200); plt.close(fig)

    # 4. Two-variable heatmaps.
    pairs = [("b_hat", "E_w"), ("burden", "interact7"), ("prior2h_steps", "yesterday_steps")]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"wspace": 0.45})
    for ax, (vx, vy) in zip(axs, pairs):
        gx = np.linspace(*S[vx].quantile([0.02, 0.98]), 25)
        gy = np.linspace(*S[vy].quantile([0.02, 0.98]), 25)
        Z = np.zeros((gy.size, gx.size))
        for i, yv in enumerate(gy):
            P = np.vstack([psi_for(typical, override={vx: xv, vy: yv}) for xv in gx])
            Z[i] = policy(P, mu, Sigma)[0]
        im = ax.pcolormesh(gx, gy, Z, cmap="RdBu_r", vmin=0.3, vmax=0.7, shading="auto")
        ax.scatter(S[vx], S[vy], s=1, color="k", alpha=0.05, rasterized=True)
        ax.set_xlabel(STATE_LABELS[vx]); ax.set_ylabel(STATE_LABELS[vy])
    fig.colorbar(im, ax=axs, label="Warm-start P(send)")
    fig.savefig(out / "fig4_heatmaps.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # 5. By participant, first fitting week only (MRT study week 2, the first
    # week with a full history: last week's CAE and 7-day summaries).
    S1 = S[S["week"] == 0]
    order = S1.groupby("uid")["pi"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.boxplot([S1.loc[S1.uid == u, "pi"] for u in order], showfliers=False, widths=0.6)
    ax.set_xticks(range(1, len(order) + 1), [str(u) for u in order], rotation=90, fontsize=7)
    ax.axhline(0.5, color="k", lw=0.5, ls=":")
    ax.set_ylabel("Warm-start P(send)"); ax.set_xlabel("MRT participant (ordered by median)")
    ax.set_title("Warm-start probability over each participant's first-week states (MRT week 2)")
    fig.tight_layout(); fig.savefig(out / "fig5_by_participant.png", dpi=200); plt.close(fig)
    g1 = S1.groupby("uid").agg(pi=("pi", "median"), b=("b_hat", "mean"))
    summary["first_week"] = {
        "n_states": int(len(S1)), "n_users": int(S1["uid"].nunique()),
        "pi_q05_q50_q95": [float(x) for x in np.quantile(S1["pi"], [0.05, 0.5, 0.95])],
        "corr_median_pi_vs_b_hat": float(np.corrcoef(g1["pi"], g1["b"])[0, 1]),
    }

    # 6. Belief uncertainty b_tilde (no full CAE that week).
    bts = [0.0, 0.05, 0.1, 0.2, 0.3]
    fig, ax = plt.subplots(figsize=(6, 3.0))
    sub = S.sample(min(len(S), 3000), random_state=1)
    data = []
    for bt in bts:
        P = np.vstack([psi_for(r, b_tilde=bt) for r in sub.itertuples()])
        data.append(policy(P, mu, Sigma)[0])
    ax.boxplot(data, labels=[str(b) for b in bts], showfliers=False)
    ax.axhline(0.5, color="k", lw=0.5, ls=":")
    ax.set_xlabel("Belief SD of CAE, $\\tilde b_w$"); ax.set_ylabel("Warm-start P(send)")
    ax.set_title("A × b_tilde has a diffuse prior (SD 1): any belief uncertainty pulls P toward 0.5")
    fig.tight_layout(); fig.savefig(out / "fig6_btilde.png", dpi=200); plt.close(fig)
    summary["btilde_pi_iqr"] = {str(b): [float(np.quantile(d, 0.25)), float(np.quantile(d, 0.75))] for b, d in zip(bts, data)}

    # 7. How long the prior dominates (random-policy data, b_tilde = 0).
    Phi_obs = []
    for uid, td in tds.items():
        for k in range(td["n_w"]):
            for idx in range(ep.N_RL_SLOTS_WEEK):
                Phi_obs.append(phi(td, k, idx, int(td["A_slot"][k, idx])))
    Phi_obs = np.vstack(Phi_obs)
    I_week = ep.N_RL_SLOTS_WEEK * (Phi_obs.T @ Phi_obs) / len(Phi_obs) / sigma2
    # The prior's share depends on the direction psi(s), so summarize it over
    # all MRT states (median and 10-90% band) rather than a few chosen states.
    weeks = np.arange(0, 25)
    plot_weeks = weeks <= 12
    Psi_s = Psi[np.random.default_rng(0).choice(len(Psi), size=min(len(Psi), 1500), replace=False)]

    def shares_over_states(Sig):
        Sinv_c = np.linalg.inv(Sig)
        v0 = np.einsum("si,ij,sj->s", Psi_s, Sig, Psi_s)
        out_ = np.empty((weeks.size, len(Psi_s)))
        for j, n in enumerate(weeks):
            Sn = np.linalg.inv(Sinv_c + n * I_week)
            out_[j] = np.einsum("si,ij,sj->s", Psi_s, Sn, Psi_s) / v0
        return out_

    def weeks_to_half(sh):
        # First week at which the share is <= 1/2 (linear interpolation);
        # states still above 1/2 at the last week are reported as > that week.
        res = np.full(sh.shape[1], np.inf)
        for s in range(sh.shape[1]):
            below = np.flatnonzero(sh[:, s] <= 0.5)
            if below.size:
                j = below[0]
                res[s] = weeks[j] - (0.5 - sh[j, s]) / (sh[j - 1, s] - sh[j, s]) if j > 0 else 0.0
        return res

    sh1 = shares_over_states(Sigma)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    q10, q50, q90 = np.quantile(sh1, [0.1, 0.5, 0.9], axis=1)
    ax.fill_between(weeks[plot_weeks], q10[plot_weeks], q90[plot_weeks], alpha=0.25, color="C0",
                    label="10-90% of MRT states")
    ax.plot(weeks[plot_weeks], q50[plot_weeks], marker="o", ms=3, color="C0", label="median state")
    ax.axhline(0.5, color="k", lw=0.5, ls=":")
    ax.set_xlabel("Weeks of the participant's data (random sending)")
    ax.set_ylabel("Remaining fraction of prior\nvariance of the advantage, $r_n$")
    ax.set_title("Reduction in prior variance of the advantage")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "fig7_prior_share.png", dpi=200); plt.close(fig)
    wh = weeks_to_half(sh1)
    summary["weeks_to_half"] = {
        "q10": float(np.quantile(wh, 0.1)), "median": float(np.median(wh)),
        "q90": float(np.quantile(wh, 0.9)), "share_after_4_weeks_median": float(q50[4]),
        "max_weeks_computed": int(weeks[-1]),
    }

    # 8. Sensitivity to the prior variance: Sigma_0 scaled by c.
    scales = [0.25, 0.5, 1.0, 2.0]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    sens = {}
    for c in scales:
        pis = policy(Psi, mu, c * Sigma)[0]
        axs[0].hist(pis, bins=np.linspace(0.2, 0.8, 61), histtype="step", lw=1.5, label=f"c = {c:g}")
        shc = sh1 if c == 1.0 else shares_over_states(c * Sigma)
        med = np.median(shc, axis=1)
        axs[1].plot(weeks[plot_weeks], med[plot_weeks], marker="o", ms=3, label=f"c = {c:g}")
        whc = weeks_to_half(shc)
        sens[str(c)] = {
            "pi_5_95": [float(np.quantile(pis, 0.05)), float(np.quantile(pis, 0.95))],
            "weeks_to_half_median_over_states": float(np.median(whc)),
        }
    axs[0].set_xlabel("Warm-start P(send)"); axs[0].set_ylabel("MRT decision times")
    axs[0].set_title("Prior covariance scaled by c"); axs[0].legend(fontsize=7)
    axs[1].axhline(0.5, color="k", lw=0.5, ls=":")
    axs[1].set_xlabel("Weeks of the participant's data")
    axs[1].set_ylabel("Median $r_n$ over states")
    axs[1].set_title("Narrower prior: slower variance reduction"); axs[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "fig8_variance_scale.png", dpi=200); plt.close(fig)
    summary["variance_scale"] = sens

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
