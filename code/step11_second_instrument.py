"""Step 11 (extension) — a second hedging instrument under Heston.

Step 7 found a risk floor under stochastic volatility: with only the stock to trade,
every hedger's PnL std is about 0.52 (0.36 under GBM), because variance risk cannot be
hedged with the stock. Here the hedger may also trade a VARIANCE SWAP, whose value moves
with the variance (market.variance_swap_path), as in Buehler et al. (2019).

Hedgers, all on the exact Step 7 Heston test set with the Heston premium:

  stock only   BS delta (current vol), W-W band (current vol), band net (BandNet, vol input)
  stock + swap classical delta-vega hedge, two-asset band net (TwoAssetBandNet)

Scenarios (stock cost, swap cost as a fraction of the swap's value):
  (0, 0)   (20 bp, 0)   (20 bp, 1%)   (20 bp, 5%)
A half-spread of 0.25 vol points on a swap worth 10 is 2.5%, so 1% is a liquid swap
and 5% an expensive one.

Usage:
    python step11_second_instrument.py                    # train what is missing, then evaluate
    python step11_second_instrument.py --only two_c0.002_s0.01 --train-only
    python step11_second_instrument.py --eval-only
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from black_scholes import heston_call_price
from common import K, N_TEST, RESULTS, TEST_SEED, payoff, save_json, savefig
from hedging import delta_hedge_holdings, hedge_leg, pnl, ww_band_holdings
from market import HestonParams, simulate_heston, variance_swap_dv, variance_swap_path
from model import BandNet, TwoAssetBandNet
from risk import cvar, make_risk
from train import train

SCENARIOS = [(0.0, 0.0), (0.002, 0.0), (0.002, 0.01), (0.002, 0.05)]
WW_SCALE = 0.5
h = HestonParams()
T_SWAP = 2 * h.T          # the swap outlives the option, so its vega does not vanish at expiry
two_name = lambda c, c2: f"two_c{c:g}_s{c2:g}"
JOBS = ["stock_c0"] + [two_name(c, c2) for c, c2 in SCENARIOS]

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="+", default=JOBS, choices=JOBS)
ap.add_argument("--iters", type=int, default=1500)
ap.add_argument("--train-only", action="store_true")
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--retrain", action="store_true")
args = ap.parse_args()

premium = float(heston_call_price(h.S0, K, T=h.T, r=h.r, v0=h.v0, kappa=h.kappa, theta=h.theta, xi=h.xi, rho=h.rho))
risk_fn = make_risk("entropic", 1.0)
sampler = lambda n, g: simulate_heston(h, n, g)
swap = lambda V: variance_swap_path(h, V, T_SWAP)
new_stock = lambda: BandNet(K, h.T, sigma_ref=h.v0**0.5, use_variance=True)
new_two = lambda: TwoAssetBandNet(K, h.T, variance_swap_dv(h, T_SWAP), h.kappa, sigma_ref=h.v0**0.5)
path = lambda name: RESULTS / f"step11_{name}.pt"


def total_pnl(S, V, d, q, c, c2):
    return pnl(S, d, payoff(S), premium, c, h.r, h.T) + hedge_leg(swap(V), q, c2)


# --- train -------------------------------------------------------------------
if not args.eval_only:
    for name in args.only:
        if path(name).exists() and not args.retrain:
            continue
        print(f"\n=== training {name} ===", flush=True)
        if name == "stock_c0":
            model = new_stock()
            train(model, sampler, payoff, premium, risk_fn, cost=0.0, r=h.r, T=h.T, n_iters=args.iters, log_every=500)
        else:
            c, c2 = next(sc for sc in SCENARIOS if two_name(*sc) == name)
            model = new_two()
            train(model, sampler, payoff, premium, risk_fn, n_iters=args.iters, log_every=500,
                  pnl_fn=lambda m, S, V: total_pnl(S, V, *m(S, V), c, c2))
        torch.save(model.state_dict(), path(name))
if args.train_only:
    raise SystemExit

# --- evaluate on the exact Step 7 test set ---------------------------------------
torch.set_grad_enabled(False)
S, V = simulate_heston(h, N_TEST, torch.Generator().manual_seed(TEST_SEED))
X = swap(V)
vol_t = V.clamp(min=1e-8).sqrt()
real_vol = ((V[:, :-1].clamp(min=0) * (h.T / h.n_steps)).sum(1) / h.T).sqrt()
flat = torch.zeros(N_TEST, 1)
turn = lambda d: (torch.cat([d, flat], 1) - torch.cat([flat, d], 1)).abs().sum(1).mean().item()
ent = lambda x: risk_fn(x).item()
IDX = torch.randint(0, N_TEST, (1000, N_TEST), generator=torch.Generator().manual_seed(99))


def boot(x, y):
    d = torch.tensor([ent(x[i]) - ent(y[i]) for i in IDX])
    return [ent(x) - ent(y), d.quantile(0.025).item(), d.quantile(0.975).item()]


def r2(y, x):
    c = torch.cov(torch.stack([y.double(), x.double()]))
    return (c[0, 1] ** 2 / (c[0, 0] * c[1, 1])).item()


def load(model, file):
    model.load_state_dict(torch.load(RESULTS / file)); model.eval(); return model


zero_q = torch.zeros(N_TEST, h.n_steps)
d_bs = delta_hedge_holdings(S, K, vol_t, h.r, h.T)
d_cl, q_cl = new_two().classical_holdings(S, V)
rows, keep = [], {}
for c, c2 in SCENARIOS:
    stock_file = "step11_stock_c0.pt" if c == 0 else f"step10_heston.pt"   # Step 10 trained the 20 bp net
    hold = {"delta": (d_bs, zero_q)}
    if c > 0:
        hold["ww"] = (ww_band_holdings(S, K, vol_t[:, :-1], h.r, h.T, c, WW_SCALE), zero_q)
    if (RESULTS / stock_file).exists():
        hold["stock_net"] = (load(new_stock(), stock_file)(S, V), zero_q)
    hold["delta_vega"] = (d_cl, q_cl)
    if path(two_name(c, c2)).exists():
        hold["two_net"] = load(new_two(), path(two_name(c, c2)).name)(S, V)
    pn = {k_: total_pnl(S, V, d, q, c, c2) for k_, (d, q) in hold.items()}
    row = {"stock_cost": c, "swap_cost": c2,
           "risk": {k_: ent(x) for k_, x in pn.items()}, "std": {k_: x.std().item() for k_, x in pn.items()},
           "mean": {k_: x.mean().item() for k_, x in pn.items()}, "cvar99": {k_: cvar(x, 0.99).item() for k_, x in pn.items()},
           "stock_turnover": {k_: turn(d) for k_, (d, q) in hold.items()},
           "swap_turnover": {k_: turn(q) for k_, (d, q) in hold.items()},
           "r2_realised_vol": {k_: r2(x, real_vol) for k_, x in pn.items()},
           "ci": {f"{a}-{b}": boot(pn[a], pn[b]) for a, b in [("two_net", "stock_net"), ("two_net", "delta_vega"),
                                                                ("delta_vega", "stock_net"), ("stock_net", "delta")]
                  if a in pn and b in pn}}
    rows.append(row); keep[c, c2] = pn
    print(f"\nstock cost {c * 1e4:.0f} bp, swap cost {c2:.0%}")
    for k_ in pn:
        print(f"  {k_:<11} risk {row['risk'][k_]:7.4f}  std {row['std'][k_]:.3f}  CVaR99 {row['cvar99'][k_]:.3f}  mean {row['mean'][k_]:+.3f}"
              f"  turnover stock {row['stock_turnover'][k_]:.2f} swap {row['swap_turnover'][k_]:.3f}  R2(real. vol) {row['r2_realised_vol'][k_]:.2f}")
    for k_, v_ in row["ci"].items():
        print(f"    {k_:<22} {v_[0]:+.4f}  [{v_[1]:+.4f}, {v_[2]:+.4f}]")

sel = torch.randperm(N_TEST, generator=torch.Generator().manual_seed(5))[:700]
pn0 = keep[0.0, 0.0]
save_json({"premium": premium, "T_swap": T_SWAP, "ww_scale": WW_SCALE, "rows": rows,
           "scatter": {k_: [[round(real_vol[i].item(), 4), round(pn0[k_][i].item(), 4)] for i in sel]
                       for k_ in ("stock_net", "two_net") if k_ in pn0}}, "step11_second_instrument.json")

# --- figure 1: risk in each scenario ------------------------------------------------
LAB = {"delta": "BS delta (current vol)", "ww": "W-W band (current vol)", "stock_net": "band net, stock only",
       "delta_vega": "classical delta-vega", "two_net": "band net, stock + swap"}
COL = {"delta": "0.6", "ww": "C1", "stock_net": "C0", "delta_vega": "C4", "two_net": "C3"}
fig, ax = plt.subplots(figsize=(11, 4.4))
w = 0.16
for j, k_ in enumerate(LAB):
    xs = [i + (j - 2) * w for i, r in enumerate(rows) if k_ in r["risk"]]
    ys = [r["risk"][k_] for r in rows if k_ in r["risk"]]
    ax.bar(xs, ys, w, color=COL[k_], label=LAB[k_])
    for x_, y_ in zip(xs, ys):
        ax.text(x_, y_, f"{y_:.3f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(range(len(rows)))
ax.set_xticklabels([f"stock {r['stock_cost'] * 1e4:.0f} bp\nswap {r['swap_cost']:.0%}" for r in rows])
ax.set(ylabel="entropic risk (lower is better)", title="Heston: hedging with the stock only vs stock + variance swap")
ax.legend(fontsize=8, ncol=2)
savefig(fig, "step11_risk_by_scenario.png")

# --- figure 2: the variance-risk floor disappears --------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for k_ in ("delta", "stock_net", "delta_vega", "two_net"):
    if k_ in pn0:
        axes[0].hist(pn0[k_].numpy(), bins=150, histtype="step", lw=1.4, density=True, color=COL[k_],
                     label=f"{LAB[k_]} (std {pn0[k_].std():.3f})")
axes[0].set(xlabel="terminal PnL", ylabel="density", xlim=(-2.5, 2), title="PnL distribution, no costs")
axes[0].legend(fontsize=7.5, loc="upper left")
for k_ in ("stock_net", "two_net"):
    if k_ in pn0:
        axes[1].scatter(real_vol[sel], pn0[k_][sel], s=6, alpha=0.5, color=COL[k_],
                        label=f"{LAB[k_]} (R² = {rows[0]['r2_realised_vol'][k_]:.2f})")
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set(xlabel="realised volatility over the 30 days", ylabel="terminal PnL", title="Exposure to realised volatility, no costs")
axes[1].legend(fontsize=8)
savefig(fig, "step11_floor.png")
