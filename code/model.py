"""Step 4 — the neural hedging policy.

A single feed-forward network F shared across time steps (time is an input),
applied recursively along each path:

    delta_k = F( t_k / T,  log(S_k/K) / (sigma_ref sqrt(T)),  delta_{k-1}  [, sqrt(v_k)/sigma_ref] )

Feeding the previous holding delta_{k-1} back in is what allows the network to
learn a no-trade region under transaction costs (it can decide "I'm close
enough, don't trade"). A closed-form delta has no notion of the current
position, which is exactly why it overtrades when trading is costly.
"""
import torch
from torch import nn

from black_scholes import bs_call_delta


class HedgeNet(nn.Module):
    def __init__(self, K: float, T: float, sigma_ref: float = 0.2,
                 use_variance: bool = False, hidden: int = 64, depth: int = 3,
                 delta_input: bool = False):
        super().__init__()
        self.K, self.T, self.sigma_ref = K, T, sigma_ref
        self.use_variance = use_variance
        self.delta_input = delta_input   # Step 9 ablation: also feed the BS delta
        n_in = 3 + int(use_variance) + int(delta_input)
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, S: torch.Tensor, V: torch.Tensor | None = None) -> torch.Tensor:
        """S: (n, N+1) paths [, V: (n, N+1) variance paths]. Returns deltas (n, N)."""
        n, n_steps = S.shape[0], S.shape[1] - 1
        scale = self.sigma_ref * self.T**0.5
        log_m = torch.log(S / self.K) / scale
        prev = torch.zeros(n, 1)
        out = []
        for k in range(n_steps):
            feats = [torch.full((n, 1), k / n_steps), log_m[:, k:k + 1], prev]
            if self.use_variance:
                feats.append(V[:, k:k + 1].clamp(min=0).sqrt() / self.sigma_ref)
            if self.delta_input:
                tau = self.T * (1 - k / n_steps)
                feats.append(bs_call_delta(S[:, k:k + 1], self.K, tau, self.sigma_ref))
            prev = self.net(torch.cat(feats, dim=1))
            out.append(prev)
        return torch.cat(out, dim=1)

    @torch.no_grad()
    def policy(self, k: int, n_steps: int, S: torch.Tensor, prev: torch.Tensor,
               vol: torch.Tensor | None = None) -> torch.Tensor:
        """Evaluate the policy on an arbitrary grid of states (for plotting)."""
        n = S.shape[0]
        feats = [torch.full((n, 1), k / n_steps),
                 (torch.log(S / self.K) / (self.sigma_ref * self.T**0.5)).view(-1, 1),
                 prev.view(-1, 1)]
        if self.use_variance:
            feats.append((vol / self.sigma_ref).view(-1, 1))
        if self.delta_input:
            tau = self.T * (1 - k / n_steps)
            feats.append(bs_call_delta(S, self.K, tau, self.sigma_ref).view(-1, 1))
        return self.net(torch.cat(feats, dim=1)).squeeze(1)


class BandNet(nn.Module):
    """Step 9 — no-transaction band network (Imaki et al., 2021).

    Instead of the next holding, the network outputs a BAND [lo_k, hi_k] and the
    holding is the previous holding clamped into it:

        delta_k = min( max(delta_{k-1}, lo_k), hi_k )

    Inside the band nothing is traded; outside, we trade to the nearest edge. This
    is the structure of the optimal policy under proportional costs (Davis, Panas &
    Zariphopoulou 1993; Whalley & Wilmott 1997), built into the architecture, so
    "do nothing" no longer has to be approximated by a smooth MLP.

    The network sees only (t_k/T, scaled log-moneyness) and outputs a centre and a
    half-width:  lo = centre - softplus(w),  hi = centre + softplus(w).
    With anchor_delta=True the centre is BS delta + network output (the network
    only learns a correction and the width); with False it must learn the whole
    curve itself.
    """

    def __init__(self, K: float, T: float, sigma_ref: float = 0.2,
                 anchor_delta: bool = True, hidden: int = 64, depth: int = 3,
                 use_variance: bool = False):
        super().__init__()
        self.K, self.T, self.sigma_ref = K, T, sigma_ref
        self.anchor_delta = anchor_delta
        self.use_variance = use_variance   # Step 10: current vol as input and in the anchor
        layers, d = [], 2 + int(use_variance)
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*layers)
        # Start with a narrow band (softplus(-4) ~ 0.018). A wide initial band would
        # contain the starting position 0 everywhere, so nothing would trade and no
        # gradient would reach the bounds.
        with torch.no_grad():
            self.net[-1].bias[1] = -4.0

    def bounds(self, k: int, n_steps: int, S: torch.Tensor, vol: torch.Tensor | None = None):
        """Band (lo, hi) at step k for spots S of shape (n,) [and vols of shape (n,)]. Differentiable."""
        n = S.shape[0]
        log_m = (torch.log(S / self.K) / (self.sigma_ref * self.T**0.5)).view(-1, 1)
        feats = [torch.full((n, 1), k / n_steps), log_m]
        if self.use_variance:
            feats.append((vol / self.sigma_ref).view(-1, 1))
        out = self.net(torch.cat(feats, dim=1))
        centre, half = out[:, 0], torch.nn.functional.softplus(out[:, 1])
        if self.anchor_delta:
            sig = vol if self.use_variance else self.sigma_ref
            centre = centre + bs_call_delta(S, self.K, self.T * (1 - k / n_steps), sig)
        return centre - half, centre + half

    def forward(self, S: torch.Tensor, V: torch.Tensor | None = None) -> torch.Tensor:
        """S: (n, N+1) paths [, V: (n, N+1) variance paths, used only if use_variance]. Returns deltas (n, N)."""
        n, n_steps = S.shape[0], S.shape[1] - 1
        prev = torch.zeros(n)
        out = []
        for k in range(n_steps):
            vol = V[:, k].clamp(min=1e-8).sqrt() if self.use_variance else None
            lo, hi = self.bounds(k, n_steps, S[:, k], vol)
            prev = torch.minimum(torch.maximum(prev, lo), hi)
            out.append(prev)
        return torch.stack(out, dim=1)

    @torch.no_grad()
    def policy(self, k: int, n_steps: int, S: torch.Tensor, prev: torch.Tensor,
               vol: torch.Tensor | None = None) -> torch.Tensor:
        """Holding chosen at step k from spots S and current holdings prev (for plotting)."""
        lo, hi = self.bounds(k, n_steps, S, vol)
        return torch.minimum(torch.maximum(prev, lo), hi)


class TwoAssetBandNet(nn.Module):
    """Step 11 — band network trading the stock AND a second instrument (a variance swap).

    One network, inputs (t_k/T, scaled log-moneyness, current vol), four outputs: a band
    centre and half-width for each instrument. Each holding is its previous value
    clamped into its own band, as in BandNet.

    Both centres are anchored on the classical delta-vega hedge and the network learns
    corrections: the stock centre on the BS delta at the current vol, the swap centre on
        q = (dC/dv) / (dX/dv),   dC/dv ~ BS vega / (2 vol) * (1 - e^{-kappa tau}) / (kappa tau)
    (BS vega, damped for mean reversion of the variance over the option's life).
    swap_dv: (N,) tensor, dX/dv at each rebalancing date (market.variance_swap_dv).
    """

    Q_SCALE = 0.1   # typical size of the swap holding, so network outputs are O(1)

    def __init__(self, K: float, T: float, swap_dv: torch.Tensor, kappa: float,
                 sigma_ref: float = 0.2, hidden: int = 64, depth: int = 3):
        super().__init__()
        self.K, self.T, self.sigma_ref, self.kappa = K, T, sigma_ref, kappa
        self.register_buffer("swap_dv", swap_dv.clone())
        layers, d = [], 3
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, 4))
        self.net = nn.Sequential(*layers)
        with torch.no_grad():                 # narrow initial bands, see BandNet
            self.net[-1].bias[1] = -4.0
            self.net[-1].bias[3] = -4.0

    def classical(self, k: int, n_steps: int, S: torch.Tensor, vol: torch.Tensor):
        """Classical delta-vega hedge at step k: (stock holding, swap holding)."""
        tau = self.T * (1 - k / n_steps)
        d1 = (torch.log(S / self.K) + 0.5 * vol**2 * tau) / (vol * tau**0.5)
        vega = S * torch.exp(-0.5 * d1**2) / (2 * torch.pi) ** 0.5 * tau**0.5
        damp = (1 - torch.exp(torch.tensor(-self.kappa * tau))) / (self.kappa * tau)
        return torch.special.ndtr(d1), vega / (2 * vol) * damp / self.swap_dv[k]

    def bounds(self, k: int, n_steps: int, S: torch.Tensor, vol: torch.Tensor):
        """((lo, hi) for the stock, (lo, hi) for the swap) at step k."""
        n = S.shape[0]
        log_m = (torch.log(S / self.K) / (self.sigma_ref * self.T**0.5)).view(-1, 1)
        x = torch.cat([torch.full((n, 1), k / n_steps), log_m, (vol / self.sigma_ref).view(-1, 1)], dim=1)
        out = self.net(x)
        d_cl, q_cl = self.classical(k, n_steps, S, vol)
        sp = torch.nn.functional.softplus
        c1, h1 = d_cl + out[:, 0], sp(out[:, 1])
        c2, h2 = q_cl + self.Q_SCALE * out[:, 2], self.Q_SCALE * sp(out[:, 3])
        return (c1 - h1, c1 + h1), (c2 - h2, c2 + h2)

    def forward(self, S: torch.Tensor, V: torch.Tensor):
        """S, V: (n, N+1). Returns (stock holdings, swap holdings), each (n, N)."""
        n, n_steps = S.shape[0], S.shape[1] - 1
        d_prev, q_prev = torch.zeros(n), torch.zeros(n)
        ds, qs = [], []
        for k in range(n_steps):
            vol = V[:, k].clamp(min=1e-8).sqrt()
            (lo1, hi1), (lo2, hi2) = self.bounds(k, n_steps, S[:, k], vol)
            d_prev = torch.minimum(torch.maximum(d_prev, lo1), hi1)
            q_prev = torch.minimum(torch.maximum(q_prev, lo2), hi2)
            ds.append(d_prev); qs.append(q_prev)
        return torch.stack(ds, dim=1), torch.stack(qs, dim=1)

    @torch.no_grad()
    def classical_holdings(self, S: torch.Tensor, V: torch.Tensor):
        """The classical delta-vega hedge on whole paths (the benchmark the bands are anchored on)."""
        n_steps = S.shape[1] - 1
        out = [self.classical(k, n_steps, S[:, k], V[:, k].clamp(min=1e-8).sqrt()) for k in range(n_steps)]
        return torch.stack([o[0] for o in out], dim=1), torch.stack([o[1] for o in out], dim=1)
