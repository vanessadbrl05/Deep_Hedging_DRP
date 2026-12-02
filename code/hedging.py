"""PnL engine shared by every hedging strategy.

Convention: we SOLD the option, received premium p0, and hedge by holding
delta_k shares over (t_k, t_{k+1}]. Terminal PnL of the seller:

    PnL = p0 + sum_k delta_k (S_{k+1} - S_k)                (hedge gains)
             - c * sum_{k=0}^{N} |delta_k - delta_{k-1}| S_k  (proportional costs)
             - payoff(S)

with delta_{-1} = 0 (start flat) and delta_N = 0 (unwind at maturity, i.e. the
option is cash-settled). Everything is expressed in discounted units
(S~_t = e^{-rt} S_t), which is exact for a self-financing strategy with a cash
account earning r. With r = 0 (our default) discounting is a no-op.

Because the delta hedge and the neural hedge both produce a holdings tensor of
shape (n_paths, n_steps), they are scored by the SAME function on the SAME
paths — which is what makes the comparison fair.
"""
import torch

from black_scholes import bs_call_delta, bs_call_gamma


def call_payoff(S: torch.Tensor, K: float) -> torch.Tensor:
    return (S[:, -1] - K).clamp(min=0.0)


def pnl(S, deltas, payoff, premium, cost=0.0, r=0.0, T=1.0):
    """Terminal PnL per path.

    S       : (n, N+1) spot paths
    deltas  : (n, N)   holdings chosen at t_0 .. t_{N-1}
    payoff  : (n,)     option payoff at T (undiscounted)
    premium : float    price received at t_0
    cost    : float    proportional transaction cost (e.g. 0.001 = 10 bp)
    """
    n_steps = deltas.shape[1]
    t = torch.linspace(0.0, T, n_steps + 1)
    S_disc = S * torch.exp(-r * t)

    gains = (deltas * S_disc.diff(dim=1)).sum(dim=1)

    flat = torch.zeros(deltas.shape[0], 1, dtype=deltas.dtype)
    trades = torch.cat([deltas, flat], dim=1) - torch.cat([flat, deltas], dim=1)  # (n, N+1)
    costs = cost * (trades.abs() * S_disc).sum(dim=1)

    return premium + gains - costs - payoff * torch.exp(torch.tensor(-r * T))


def delta_hedge_holdings(S, K, sigma, r, T):
    """Classical discrete BS delta hedge. sigma may be a scalar or an (n, N+1)
    tensor of per-path, per-time vols (used for the Heston 'local vol' hedger)."""
    n_steps = S.shape[1] - 1
    t = torch.linspace(0.0, T, n_steps + 1)
    tau = (T - t[:-1]).expand(S.shape[0], -1)
    sig = sigma[:, :-1] if torch.is_tensor(sigma) and sigma.dim() == 2 else sigma
    return bs_call_delta(S[:, :-1], K, tau, sig, r)


def ww_band_halfwidth(S, K, sigma, r, T_minus_t, cost, scale=1.0, risk_aversion=1.0):
    """Whalley & Wilmott (1997) asymptotic no-trade band half-width around BS delta:
        H = scale * ( 3/2 * exp(-r tau) * c * S * Gamma^2 / gamma )^(1/3)
    (small costs, continuous trading, exponential utility with risk aversion gamma)."""
    G = bs_call_gamma(S, K, T_minus_t, sigma, r)
    disc = torch.exp(-r * torch.as_tensor(T_minus_t, dtype=torch.float32))
    return scale * (1.5 * disc * cost * S * G**2 / risk_aversion) ** (1 / 3)


def ww_band_holdings(S, K, sigma, r, T, cost, scale=1.0, risk_aversion=1.0):
    """Classical band hedger: keep the holding inside [delta - H, delta + H],
    trading to the nearest edge when it falls outside. Starts flat."""
    n, n_steps = S.shape[0], S.shape[1] - 1
    t = torch.linspace(0.0, T, n_steps + 1)
    tau = (T - t[:-1]).expand(n, -1)
    d = bs_call_delta(S[:, :-1], K, tau, sigma, r)
    H = ww_band_halfwidth(S[:, :-1], K, sigma, r, tau, cost, scale, risk_aversion)
    out = torch.empty_like(d)
    prev = torch.zeros(n)
    for k in range(n_steps):
        prev = torch.minimum(torch.maximum(prev, d[:, k] - H[:, k]), d[:, k] + H[:, k])
        out[:, k] = prev
    return out


def hedge_leg(X, q, cost=0.0):
    """Trading PnL of one extra hedging instrument (Step 11): gains minus proportional
    costs, with the same conventions as pnl(): start flat, unwind at maturity, r = 0.

    X: (n, N+1) instrument value paths;  q: (n, N) holdings.  Returns (n,).
    Total PnL with two instruments = pnl(S, deltas, ...) + hedge_leg(X, q, cost_2).
    """
    gains = (q * X.diff(dim=1)).sum(dim=1)
    flat = torch.zeros(q.shape[0], 1, dtype=q.dtype)
    trades = torch.cat([q, flat], dim=1) - torch.cat([flat, q], dim=1)
    return gains - cost * (trades.abs() * X).sum(dim=1)
