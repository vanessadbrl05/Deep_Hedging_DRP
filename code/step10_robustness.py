"""Step 10 (extension) — robustness: does the hedger know finance, or just its simulator?

Every earlier step trains and tests in the same model. Here hedgers trained in the
default market (GBM, sigma = 20%, mu = 5%) are tested, at 20 bp cost, in markets they
never saw:

  A. wrong volatility   true sigma from 10% to 40%
  B. wrong drift        mu from -50% to +50%
  C. jumps              Merton jump-diffusion
  D. stochastic vol     Heston (the exact Step 7 test set)

and compared with networks trained FOR robustness or for the test market:

  robust     band net trained on sigma ~ U[10%, 40%], not told sigma
  volaware   band net trained on sigma ~ U[10%, 40%], told sigma (input + delta anchor)
  spec_s*    band nets trained at a single sigma (the specialists)
  merton     band net trained on Merton paths
  heston     band net trained on Heston paths, told the current vol

Premiums are always the fair price in the TEST market, so every number is pure hedging
risk and hedgers are comparable within a market (the premium is a common shift).

Usage:
    python step10_robustness.py                              # train what is missing, then evaluate
    python step10_robustness.py --only robust spec_s0.1 --train-only
    python step10_robustness.py --eval-only
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from black_scholes import bs_call_price, heston_call_price, merton_call_price
from common import K, N_TEST, RESULTS, TEST_SEED, default_gbm, payoff, save_json, savefig
from hedging import delta_hedge_holdings, pnl, ww_band_holdings
from market import (HestonParams, MertonParams, simulate_gbm, simulate_gbm_mixed_vol,
                    simulate_heston, simulate_merton)
from model import BandNet, HedgeNet
from risk import make_risk
from train import train

COST = 0.002
SIG_LO, SIG_HI = 0.10, 0.40
SIGMAS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
DRIFTS = [-0.5, -0.2, 0.05, 0.2, 0.5]
WW_SCALE = 0.5            # the scale Step 9 found best at 20 bp in the default market
TRAINED = ["robust", "volaware", "spec_s0.1", "spec_s0.3", "spec_s0.4", "merton", "heston"]

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="+", default=TRAINED, choices=TRAINED)
ap.add_argument("--iters", type=int, default=1500)
ap.add_argument("--train-only", action="store_true")
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--retrain", action="store_true")
args = ap.parse_args()

p = default_gbm()
mer, hes = MertonParams(), HestonParams()
risk_fn = make_risk("entropic", 1.0)
bs_prem = lambda sig: bs_call_price(p.S0, K, p.T, sig, p.r)
merton_prem = merton_call_price(mer.S0, K, mer.T, mer.r, mer.sigma, mer.lam, mer.mu_j, mer.sigma_j)
heston_prem = float(heston_call_price(hes.S0, K, T=hes.T, r=hes.r, v0=hes.v0, kappa=hes.kappa,
                                      theta=hes.theta, xi=hes.xi, rho=hes.rho))


def build(name):
    if name in ("robust", "merton"):
        return BandNet(K, p.T, sigma_ref=p.sigma)
    if name in ("volaware", "heston"):
        return BandNet(K, p.T, sigma_ref=p.sigma, use_variance=True)
    if name.startswith("spec_s"):
        return BandNet(K, p.T, sigma_ref=float(name[6:]))
    raise ValueError(name)


def setup(name):
    """(sampler, premium) used to train `name`."""
    if name in ("robust", "volaware"):
        return (lambda n, g: simulate_gbm_mixed_vol(p, n, SIG_LO, SIG_HI, g),
                lambda S, V: bs_prem(V[:, 0].sqrt()))
    if name.startswith("spec_s"):
        ps = default_gbm(sigma=float(name[6:]))
        return (lambda n, g: (simulate_gbm(ps, n, g), None)), bs_prem(ps.sigma).item()
    if name == "merton":
        return (lambda n, g: (simulate_merton(mer, n, g), None)), merton_prem
    if name == "heston":
        return (lambda n, g: simulate_heston(hes, n, g)), heston_prem


path = lambda name: RESULTS / f"step10_{name}.pt"

# --- train -------------------------------------------------------------------
if not args.eval_only:
    for name in args.only:
        if path(name).exists() and not args.retrain:
            continue
        print(f"\n=== training {name} (cost {COST * 1e4:.0f} bp) ===", flush=True)
        model = build(name)
        sampler, prem = setup(name)
        train(model, sampler, payoff, prem, risk_fn, cost=COST, r=p.r, T=p.T,
              n_iters=args.iters, log_every=500)
        torch.save(model.state_dict(), path(name))
if args.train_only:
    raise SystemExit

# --- evaluate ------------------------------------------------------------------
torch.set_grad_enabled(False)


def load(model, file):
    model.load_state_dict(torch.load(RESULTS / file)); model.eval(); return model


nets = {"mlp": load(HedgeNet(K, p.T, sigma_ref=p.sigma), f"step6_model_c{COST:g}.pt"),
        "band": load(BandNet(K, p.T, sigma_ref=p.sigma), f"step9_band_c{COST:g}.pt")}
for name in TRAINED:
    if path(name).exists():
        nets[name] = load(build(name), path(name).name)
nets["spec_s0.2"] = nets["band"]          # the Step 9 band net IS the sigma = 20% specialist

IDX = torch.randint(0, N_TEST, (1000, N_TEST), generator=torch.Generator().manual_seed(99))
ent = lambda x: risk_fn(x).item()


def boot(x, y):
    d = torch.tensor([ent(x[i]) - ent(y[i]) for i in IDX])
    return [ent(x) - ent(y), d.quantile(0.025).item(), d.quantile(0.975).item()]


def score(S, hold, prem, pairs):
    pn = {h: pnl(S, d, payoff(S), prem, COST, p.r, p.T) for h, d in hold.items()}
    flat = torch.zeros(S.shape[0], 1)
    turn = {h: (torch.cat([d, flat], 1) - torch.cat([flat, d], 1)).abs().sum(1).mean().item() for h, d in hold.items()}
    return {"risk": {h: ent(x) for h, x in pn.items()}, "turnover": turn,
            "mean": {h: x.mean().item() for h, x in pn.items()}, "std": {h: x.std().item() for h, x in pn.items()},
            "ci": {f"{a}-{b}": boot(pn[a], pn[b]) for a, b in pairs if a in pn and b in pn}}


def show(title, res):
    print(f"\n{title}")
    for h, v in res["risk"].items():
        print(f"  {h:<18} risk {v:8.4f}   turnover {res['turnover'][h]:.3f}")
    for k_, v_ in res["ci"].items():
        print(f"    {k_:<24} {v_[0]:+.4f}  [{v_[1]:+.4f}, {v_[2]:+.4f}]")


const_var = lambda S, sig: torch.full_like(S, sig**2)
OUT = {"cost": COST, "ww_scale": WW_SCALE, "merton_premium": merton_prem, "heston_premium": heston_prem}

# A. wrong volatility ----------------------------------------------------------
OUT["vol"] = []
for i, sig in enumerate(SIGMAS):
    pt = default_gbm(sigma=sig)
    S = simulate_gbm(pt, N_TEST, torch.Generator().manual_seed(TEST_SEED + (0 if sig == p.sigma else 100 + i)))
    hold = {"delta_assumed": delta_hedge_holdings(S, K, p.sigma, p.r, p.T),
            "delta_true": delta_hedge_holdings(S, K, sig, p.r, p.T),
            "ww_true": ww_band_holdings(S, K, sig, p.r, p.T, COST, WW_SCALE),
            "mlp": nets["mlp"](S), "band": nets["band"](S)}
    if "robust" in nets: hold["robust"] = nets["robust"](S)
    if "volaware" in nets: hold["volaware"] = nets["volaware"](S, const_var(S, sig))
    if f"spec_s{sig:g}" in nets: hold["specialist"] = nets[f"spec_s{sig:g}"](S)
    res = score(S, hold, bs_prem(sig).item(), [("band", "delta_true"), ("robust", "delta_true"), ("volaware", "delta_true"),
                                               ("volaware", "ww_true"), ("volaware", "specialist"), ("robust", "volaware")])
    res["sigma"] = sig
    OUT["vol"].append(res)
    show(f"A. true sigma = {sig:.0%}  (hedgers trained at 20% unless noted)", res)

# B. wrong drift -----------------------------------------------------------------
OUT["drift"] = []
for i, mu in enumerate(DRIFTS):
    pt = default_gbm(mu=mu)
    S = simulate_gbm(pt, N_TEST, torch.Generator().manual_seed(TEST_SEED + (0 if mu == p.mu else 200 + i)))
    hold = {"delta": delta_hedge_holdings(S, K, p.sigma, p.r, p.T),
            "ww": ww_band_holdings(S, K, p.sigma, p.r, p.T, COST, WW_SCALE),
            "mlp": nets["mlp"](S), "band": nets["band"](S)}
    if "robust" in nets: hold["robust"] = nets["robust"](S)
    if "volaware" in nets: hold["volaware"] = nets["volaware"](S, const_var(S, p.sigma))
    res = score(S, hold, bs_prem(p.sigma).item(), [("band", "delta"), ("band", "ww"), ("mlp", "delta")])
    res["mu"] = mu
    OUT["drift"].append(res)
    show(f"B. true drift = {mu:+.0%}", res)

# C. jumps -------------------------------------------------------------------------
S = simulate_merton(mer, N_TEST, torch.Generator().manual_seed(TEST_SEED + 300))
hold = {"delta": delta_hedge_holdings(S, K, mer.sigma, p.r, p.T),
        "delta_totalvol": delta_hedge_holdings(S, K, mer.total_vol, p.r, p.T),
        "ww": ww_band_holdings(S, K, mer.sigma, p.r, p.T, COST, WW_SCALE),
        "mlp": nets["mlp"](S), "band": nets["band"](S)}
if "robust" in nets: hold["robust"] = nets["robust"](S)
if "volaware" in nets: hold["volaware_totalvol"] = nets["volaware"](S, const_var(S, mer.total_vol))
if "merton" in nets: hold["merton_trained"] = nets["merton"](S)
OUT["merton"] = score(S, hold, merton_prem, [("band", "delta"), ("band", "merton_trained"), ("robust", "merton_trained"),
                                              ("volaware_totalvol", "merton_trained"), ("merton_trained", "delta_totalvol")])
lr = torch.log(S[:, 1:] / S[:, :-1])
OUT["merton"]["frac_paths_with_5pct_move"] = (lr.abs().max(1).values > 0.05).float().mean().item()
show(f"C. Merton jumps (lambda={mer.lam}, total vol {mer.total_vol:.1%})", OUT["merton"])

# D. Heston: the exact Step 7 test set --------------------------------------------------
S, V = simulate_heston(hes, N_TEST, torch.Generator().manual_seed(TEST_SEED))
vol_t = V.clamp(min=1e-8).sqrt()
hold = {"delta_const": delta_hedge_holdings(S, K, hes.v0**0.5, p.r, p.T),
        "delta_vol_t": delta_hedge_holdings(S, K, vol_t, p.r, p.T),
        "ww_vol_t": ww_band_holdings(S, K, vol_t[:, :-1], p.r, p.T, COST, WW_SCALE),
        "mlp": nets["mlp"](S), "band": nets["band"](S)}
if "robust" in nets: hold["robust"] = nets["robust"](S)
if "volaware" in nets: hold["volaware_vol_t"] = nets["volaware"](S, V)
if "heston" in nets: hold["heston_trained"] = nets["heston"](S, V)
OUT["heston"] = score(S, hold, heston_prem, [("band", "delta_const"), ("volaware_vol_t", "delta_vol_t"), ("volaware_vol_t", "heston_trained"),
                                              ("heston_trained", "ww_vol_t"), ("band", "heston_trained")])
pub = json.loads((RESULTS / f"step7_heston_c{COST:g}.json").read_text())["results"]
OUT["heston"]["step7_published"] = {k: v["entropic(1)"] for k, v in pub.items()}
OUT["heston"]["repro_delta_const_diff"] = abs(OUT["heston"]["risk"]["delta_const"] - pub["BS delta (const vol)"]["entropic(1)"])
show("D. Heston (Step 7 test set)", OUT["heston"])
print("  Step 7 published:", {k: round(v, 4) for k, v in OUT["heston"]["step7_published"].items()})
save_json(OUT, "step10_robustness.json")

# --- figure 1: volatility sweep ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
x = np.arange(len(SIGMAS))
style = {"delta_assumed": ("0.5", "v--", "BS delta, assumes 20%"), "ww_true": ("C1", "s--", "W-W band, true vol"),
         "mlp": ("C0", "o-", "MLP, trained at 20%"), "band": ("C3", "D-", "band net, trained at 20%"),
         "robust": ("C4", "^-", "band net, robust (vol unknown)"), "volaware": ("C2", "P-", "band net, vol-aware"),
         "specialist": ("k", "x:", "band net, specialist")}
for h, (col, fmt, lab) in style.items():
    ys = [100 * (r["risk"][h] / r["risk"]["delta_true"] - 1) if h in r["risk"] else np.nan for r in OUT["vol"]]
    axes[0].plot(x, ys, fmt, color=col, label=lab, ms=7)
axes[0].axhline(0, color="k", lw=1)
axes[0].set_xticks(x); axes[0].set_xticklabels([f"{s:.0%}" for s in SIGMAS])
axes[0].set(xlabel="true volatility", ylabel="entropic risk vs BS delta with the TRUE vol (%)", ylim=(-45, 60),
            title=f"Wrong volatility ({COST * 1e4:.0f} bp): risk relative to an oracle delta hedge")
axes[0].legend(fontsize=7.5, ncol=2, loc="upper center")
x = np.arange(len(DRIFTS))
for h, (col, fmt, lab) in {"ww": ("C1", "s--", "W-W band"), "mlp": ("C0", "o-", "MLP"), "band": ("C3", "D-", "band net")}.items():
    axes[1].plot(x, [100 * (r["risk"][h] / r["risk"]["delta"] - 1) for r in OUT["drift"]], fmt, color=col, label=lab, ms=7)
axes[1].axhline(0, color="k", lw=1)
axes[1].set_xticks(x); axes[1].set_xticklabels([f"{m:+.0%}" for m in DRIFTS])
axes[1].set(xlabel="true drift (trained at +5%)", ylabel="entropic risk vs BS delta (%)", title="Wrong drift")
axes[1].legend(fontsize=8)
savefig(fig, "step10_vol_and_drift.png")

# --- figure 2: jumps and stochastic vol ---------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, key, title, order in [
        (axes[0], "merton", "Merton jumps", ["delta", "delta_totalvol", "ww", "mlp", "band", "robust", "volaware_totalvol", "merton_trained"]),
        (axes[1], "heston", "Heston stochastic vol", ["delta_const", "delta_vol_t", "ww_vol_t", "mlp", "band", "robust", "volaware_vol_t", "heston_trained"])]:
    hs = [h for h in order if h in OUT[key]["risk"]]
    vals = [OUT[key]["risk"][h] for h in hs]
    cols = ["0.6" if h.startswith(("delta", "ww")) else ("C2" if h.endswith("trained") else "C3") for h in hs]
    ax.barh(range(len(hs)), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(hs))); ax.set_yticklabels(hs, fontsize=8); ax.invert_yaxis()
    ax.set(xlabel="entropic risk (lower is better)", title=f"{title}, {COST * 1e4:.0f} bp", xlim=(0, max(vals) * 1.15))
savefig(fig, "step10_jumps_and_heston.png")
