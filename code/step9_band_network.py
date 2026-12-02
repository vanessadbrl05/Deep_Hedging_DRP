"""Step 9 (extension) — can the network learn a no-trade band?

Step 6 found that the MLP hedger learns smooth partial adjustment, and that a
Whalley-Wilmott band with one tuned constant beats it at 5-20 bp. Here the band
is built into the architecture (model.BandNet) and compared, at every cost level
of Step 6 and on the same test paths, in a 2x2 design:

                     no delta given          BS delta given
    MLP output       mlp   (Step 6 nets)     mlp_delta  (delta as an input)
    band output      band_free               band       (band centred on delta)

so that "the band structure helps" can be told apart from "knowing delta helps".
Classical references: BS delta, and the Whalley-Wilmott band at its theoretical
width and at the best of eight scalings (the latter is tuned on the test paths).

Usage:
    python step9_band_network.py                       # train what is missing, then evaluate
    python step9_band_network.py --variants band --costs 0.002 --train-only
    python step9_band_network.py --eval-only
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from black_scholes import bs_call_delta
from common import (K, RESULTS, bs_premium, default_gbm, gbm_sampler, gbm_test_set,
                    payoff, save_json, savefig)
from hedging import delta_hedge_holdings, pnl, ww_band_halfwidth, ww_band_holdings
from model import BandNet, HedgeNet
from risk import make_risk, summary
from train import train

COSTS = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01]
NEW = ["mlp_delta", "band_free", "band"]            # variants trained by this script
LABEL = {"delta": "BS delta", "ww": "W-W band, theory", "ww_tuned": "W-W band, tuned",
         "mlp": "MLP (Step 6)", "mlp_delta": "MLP + delta input",
         "band_free": "band net, no delta", "band": "band net"}
WW_SCALES = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=NEW, choices=NEW)
ap.add_argument("--costs", type=float, nargs="+", default=COSTS)
ap.add_argument("--iters", type=int, default=1500)
ap.add_argument("--train-only", action="store_true")
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--retrain", action="store_true")
ap.add_argument("--show-cost", type=float, default=0.002)
args = ap.parse_args()

p = default_gbm()
premium = bs_premium(p)
risk_fn = make_risk("entropic", 1.0)


def build(variant):
    if variant == "mlp":
        return HedgeNet(K, p.T, sigma_ref=p.sigma)
    if variant == "mlp_delta":
        return HedgeNet(K, p.T, sigma_ref=p.sigma, delta_input=True)
    return BandNet(K, p.T, sigma_ref=p.sigma, anchor_delta=(variant == "band"))


def path(variant, c):
    return RESULTS / (f"step6_model_c{c:g}.pt" if variant == "mlp" else f"step9_{variant}_c{c:g}.pt")


# --- train -------------------------------------------------------------------
if not args.eval_only:
    for v in args.variants:
        for c in args.costs:
            if path(v, c).exists() and not args.retrain:
                continue
            print(f"\n=== {v}, cost = {c * 1e4:.0f} bp ===", flush=True)
            model = build(v)
            train(model, gbm_sampler(p), payoff, premium, risk_fn, cost=c, r=p.r, T=p.T,
                  n_iters=args.iters, log_every=500)
            torch.save(model.state_dict(), path(v, c))
if args.train_only:
    raise SystemExit

# --- evaluate everything on the shared test set ---------------------------------
torch.set_grad_enabled(False)
S = gbm_test_set(p)
n, N = S.shape[0], S.shape[1] - 1
d_bs = delta_hedge_holdings(S, K, p.sigma, p.r, p.T)
flat = torch.zeros(n, 1)
IDX = torch.randint(0, n, (1000, n), generator=torch.Generator().manual_seed(99))


def turnover(d):
    return (torch.cat([d, flat], 1) - torch.cat([flat, d], 1)).abs().sum(1).mean().item()


def ent(x):
    return risk_fn(x).item()


def boot(x, y):
    """entropic(x) - entropic(y) with a 95% paired-bootstrap interval."""
    d = torch.tensor([ent(x[i]) - ent(y[i]) for i in IDX])
    return [ent(x) - ent(y), d.quantile(0.025).item(), d.quantile(0.975).item()]


models, rows = {}, []
for c in COSTS:
    P = lambda d: pnl(S, d, payoff(S), premium, c, p.r, p.T)
    hold = {"delta": d_bs}
    if c > 0:
        hold["ww"] = ww_band_holdings(S, K, p.sigma, p.r, p.T, c)
        best = min(WW_SCALES, key=lambda s: ent(P(ww_band_holdings(S, K, p.sigma, p.r, p.T, c, s))))
        hold["ww_tuned"] = ww_band_holdings(S, K, p.sigma, p.r, p.T, c, best)
    for v in ["mlp"] + NEW:
        if path(v, c).exists():
            m = build(v); m.load_state_dict(torch.load(path(v, c))); m.eval()
            models[v, c] = m; hold[v] = m(S)
    pn = {h: P(d) for h, d in hold.items()}
    row = {"cost": c, "ww_tuned_scale": best if c > 0 else None,
           "risk": {h: ent(x) for h, x in pn.items()},
           "turnover": {h: turnover(d) for h, d in hold.items()},
           "summary": {h: summary(x) for h, x in pn.items()}, "ci": {}}
    for a, b in [("band", "mlp"), ("band", "ww_tuned"), ("band", "delta"), ("band", "mlp_delta"),
                 ("band", "band_free"), ("band_free", "mlp"), ("mlp_delta", "mlp")]:
        if a in pn and b in pn:
            row["ci"][f"{a}-{b}"] = boot(pn[a], pn[b])
    rows.append(row)
    print(f"\ncost {c * 1e4:.0f} bp" + (f"  (W-W tuned scale {best})" if c > 0 else ""))
    for h in pn:
        print(f"  {LABEL[h]:<22} risk {row['risk'][h]:8.4f}   turnover {row['turnover'][h]:.3f}")
    for k_, v_ in row["ci"].items():
        print(f"    {k_:<20} {v_[0]:+.4f}  [{v_[1]:+.4f}, {v_[2]:+.4f}]")

# learned band against the Whalley-Wilmott formula, at mid-life
k = N // 2
spots = torch.linspace(88, 112, 241)
tau = p.T * (1 - k / N)
band_curves = {}
for c in COSTS[1:]:
    if ("band", c) not in models:
        continue
    lo, hi = models["band", c].bounds(k, N, spots)
    row = next(r for r in rows if r["cost"] == c)
    band_curves[f"{c:g}"] = {"lo": lo.tolist(), "hi": hi.tolist(),
                             "ww_half": ww_band_halfwidth(spots, K, p.sigma, p.r, tau, c).tolist(),
                             "ww_scale": row["ww_tuned_scale"]}
bs_mid = bs_call_delta(spots, K, tau, p.sigma, p.r).numpy()
spots_np = spots.numpy()
save_json({"rows": rows, "band_day": k, "spots": spots_np.tolist(), "bs_delta": bs_mid.tolist(),
           "band_curves": band_curves}, "step9_band_network.json")

# --- figure 1: risk relative to delta -------------------------------------------
x = np.arange(1, len(COSTS))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
style = {"ww_tuned": ("C1", "s--"), "mlp": ("C0", "o-"), "mlp_delta": ("C9", "o:"),
         "band_free": ("C2", "^:"), "band": ("C3", "D-")}
for h, (col, fmt) in style.items():
    ys = [100 * (r["risk"][h] / r["risk"]["delta"] - 1) if h in r["risk"] else np.nan for r in rows[1:]]
    axes[0].plot(x, ys, fmt, color=col, label=LABEL[h])
    ys = [r["turnover"].get(h, np.nan) for r in rows[1:]]
    axes[1].plot(x, ys, fmt, color=col, label=LABEL[h])
axes[1].plot(x, [r["turnover"]["delta"] for r in rows[1:]], "k-", lw=1, label="BS delta")
for ax in axes:
    ax.set_xticks(x); ax.set_xticklabels([f"{c * 1e4:.0f}" for c in COSTS[1:]]); ax.set_xlabel("proportional cost (bp)")
axes[0].axhline(0, color="k", lw=1)
axes[0].set(ylabel="entropic risk vs BS delta (%)", title="Risk relative to delta (lower is better)")
axes[1].set(ylabel="mean shares traded", title="Turnover")
axes[0].legend(fontsize=8)
savefig(fig, "step9_risk_vs_cost.png")

# --- figure 2: the learned band against theory -------------------------------------
shown = [c for c in (0.0005, 0.002, 0.01) if f"{c:g}" in band_curves]
fig, axes = plt.subplots(1, len(shown), figsize=(4.4 * len(shown), 4), sharey=True)
for ax, c in zip(np.atleast_1d(axes), shown):
    b = band_curves[f"{c:g}"]
    lo, hi, H = np.array(b["lo"]), np.array(b["hi"]), np.array(b["ww_half"])
    ax.fill_between(spots_np, lo, hi, color="C3", alpha=0.25, label="learned band")
    ax.plot(spots_np, bs_mid, "k-", lw=1, label="BS delta")
    ax.plot(spots_np, bs_mid - H, "C1--", lw=1, label="W-W band (theory)")
    ax.plot(spots_np, bs_mid + H, "C1--", lw=1)
    ax.set(xlabel="spot", title=f"{c * 1e4:.0f} bp, day {k}")
np.atleast_1d(axes)[0].set_ylabel("holding")
np.atleast_1d(axes)[0].legend(fontsize=8, loc="upper left")
savefig(fig, "step9_learned_band.png")

# --- figure 3: holdings along one path ---------------------------------------------
c = args.show_cost
if ("band", c) in models:
    i = 3
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.step(range(N), d_bs[i], where="post", color="k", lw=1, label="BS delta")
    ax.step(range(N), models["mlp", c](S[i:i + 1])[0], where="post", color="C0", label="MLP (Step 6)")
    ax.step(range(N), models["band", c](S[i:i + 1])[0], where="post", color="C3", label="band net")
    ax.set(xlabel="day", ylabel="holding", title=f"Holdings along one path (cost {c * 1e4:.0f} bp)")
    ax.legend(fontsize=8)
    savefig(fig, "step9_sample_path.png")
