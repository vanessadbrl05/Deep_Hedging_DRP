# Deep_Hedging_DRP
This is a project that aims to hedge options using a neural network policy insead of a closed form dela, and thus compare the two.

---

Following Buehler, Gonon, Teichmann & Wood (2019), *Deep Hedging*, a neural network learns a hedging
strategy for a short European call by directly minimising a risk measure of the terminal PnL.
It is compared with discrete Black–Scholes delta hedging on identical simulated paths: first in a
frictionless GBM market, then with proportional transaction costs, then under Heston stochastic
volatility.

## 1. Installation

Requires Python 3.10+ (tested with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11, PyTorch 2.15).

```bash
git clone https://github.com/vanessadbrl05/Deep_Hedging_DRP.git
```

```bash
cd Deep_Hedging_DRP
```

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

No GPU is needed. Installing the CPU-only PyTorch build first avoids a multi-GB CUDA download:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -r requirements.txt
```

(Plain `pip install -r requirements.txt` also works; it just downloads the larger CUDA build of PyTorch.)

## 2. Reproducing the experiments

Run every script from inside `code/`. Each one writes figures (`.png`), metrics (`.json`), and trained
weights (`.pt`) to `results/`.

```bash
cd code
```

| Command | What it does | Runtime* |
|---|---|---|
| `python step3_delta_baseline.py` | Checks the simulator against the BS price; delta-hedge baseline; hedging error vs rebalancing frequency | ~5 s |
| `python step5_deep_vs_delta.py` | Trains the deep hedger with no frictions and compares it with delta | ~3 min |
| `python step6_transaction_costs.py` | Retrains at 0, 5, 10, 20, 50, 100 bp proportional cost; plots the gap and turnover | ~13 min |
| `python step7_heston.py` | Heston market, no costs: classical SV hedgers vs deep (vol hidden / vol as state) | ~7 min |
| `python step7_heston.py --cost 0.002` | Same, with 20 bp costs | ~7 min |
| `python step8_risk_ablation.py` | Trains with mean–std, entropic, and CVaR at 20 bp; scores every net under every metric | ~8 min |
| `python step9_band_network.py` | Extension: no-transaction band network vs MLP, in a 2×2 design with/without the BS delta, at every Step 6 cost | ~35 min |
| `python step10_robustness.py` | Extension: Step 6/9 hedgers tested under wrong vol, wrong drift, jumps and Heston; band nets trained for robustness | ~15 min |
| `python step11_second_instrument.py` | Extension: Heston with a variance swap as a second hedging instrument; two-asset band net vs stock-only and delta–vega | ~12 min |

\*On 4 CPU cores. Steps 3–8 take about 40 minutes; Step 10 needs the Step 6, 7 and 9 outputs (7 networks, parallelise with `--only … --train-only`); Step 9 needs the Step 6 models and adds about 35 (18 networks; run one process per `--variants` value with `--train-only` to parallelise, then `--eval-only`).

To run everything and keep the console logs:

```bash
for s in step3_delta_baseline step5_deep_vs_delta step6_transaction_costs step7_heston step8_risk_ablation; do python -u $s.py | tee ../results/${s%%_*}_log.txt; done; python -u step7_heston.py --cost 0.002 | tee ../results/step7_log_c0.002.txt
```

Useful flags (training scripts): `--risk {mean_std,entropic,cvar}`, `--risk-param` (λ for mean–std/entropic,
α for CVaR), `--iters`. Step 6 also takes `--costs ...` and `--show-cost`; Steps 7 and 8 take `--cost`.

Test paths and training use fixed seeds. Multithreaded CPU kernels are not bit-for-bit deterministic, so
retrained numbers can differ from those below in the third decimal place. The conclusions do not change.

## 3. Code map

| File | Role |
|---|---|
| `code/market.py` | GBM (exact), Heston (full-truncation Euler), Merton jump-diffusion and mixed-volatility GBM path simulators under the real-world measure |
| `code/black_scholes.py` | BS price, delta, and gamma (torch, vectorised); Heston call price via Fourier inversion; Merton series price |
| `code/hedging.py` | **The single PnL engine** shared by every hedger; BS delta-hedge holdings; Whalley–Wilmott band hedger; `hedge_leg` for extra instruments |
| `code/risk.py` | mean–std, entropic, and CVaR risk measures; evaluation summary table |
| `code/model.py` | `HedgeNet`: an MLP shared across time. Inputs: time, log-moneyness, current holding [, vol]. Output: next hedge ratio. `BandNet`: outputs a no-trade band; the holding is the previous holding clamped into it. `TwoAssetBandNet`: one band per instrument (stock and variance swap) |
| `code/train.py` | Adam with cosine LR decay; a fresh batch of 4,096 simulated paths at every iteration |
| `code/common.py` | Default market, fixed 20,000-path test set, save helpers |

### Conventions

- We are the **seller** of the option: PnL = premium + hedge gains − transaction costs − payoff.
- The hedge starts flat and is unwound at maturity (cash settlement), so costs are paid on both ends.
- Costs are proportional: `c · |Δholding| · S`, so `c = 0.002` means 20 bp.
- Market: S0 = K = 100, σ = 20%, μ = 5% (real-world drift), r = 0, T = 30 days, daily rebalancing (N = 30).
- Heston: v0 = θ = 0.04, κ = 1.5, ξ = 0.5, ρ = −0.7.
- Risk measures are monetary ("cash needed to make the position acceptable"); **lower is better**.
- All hedgers are evaluated on **the same 20,000 test paths** (fixed seed), never seen in training.

## 4. Results

### Steps 2–3: simulator check and delta baseline
- Monte Carlo price under Q is 2.2915 ± 0.0096, against the Black–Scholes price of 2.2871.
- The daily delta hedge has PnL mean 0.001 and std 0.359. The hedge is fair but imperfect.
- The PnL std scales as N^−0.48 in the number of rebalancing dates (theory: N^−0.5). Discrete
  rebalancing is what breaks the perfect hedge.
- Figures: `step3_delta_pnl_hist.png`, `step3_error_vs_rebalancing.png`.

### Step 5: frictionless, deep vs delta
| | std | CVaR95 | entropic(1) | mean–std(1) |
|---|---|---|---|---|
| delta | 0.359 | 0.836 | 0.0670 | 0.3580 |
| deep (trained on mean–std) | 0.363 | 0.844 | 0.0666 | 0.3607 |

The network **matches delta** (within 0.75%) and recovers the N(d1) curve, including its sharpening
toward expiry, without ever being told the formula (`step5_policy_vs_delta.png`).

### Step 6: transaction costs (entropic risk, λ = 1)
| cost | delta | deep | deep improvement | turnover delta → deep |
|---|---|---|---|---|
| 0 bp | 0.067 | 0.070 | −3.8% | 2.74 → 2.74 |
| 5 bp | 0.209 | 0.196 | 6.1% | 2.74 → 2.41 |
| 10 bp | 0.353 | 0.312 | 11.5% | 2.74 → 2.22 |
| 20 bp | 0.646 | 0.522 | 19.1% | 2.74 → 1.97 |
| 50 bp | 1.560 | 1.076 | 31.0% | 2.74 → 1.69 |
| 100 bp | 3.199 | 1.911 | 40.3% | 2.74 → 1.52 |

Delta ignores costs, so its turnover never changes. The network uses its current holding to damp its
trades, moving only part of the way toward delta (`step6_trade_size.png`). The gap widens steadily
with cost (`step6_cost_sweep.png`).

### Step 7: Heston (entropic risk / CVaR99)
| hedger | no costs | 20 bp costs |
|---|---|---|
| BS delta, constant vol | 0.172 / 1.98 | 0.767 / 2.81 |
| BS delta, current vol √v_t | 0.157 / 1.69 | 0.727 / 2.41 |
| minimum-variance delta | 0.175 / 1.70 | 0.758 / 2.45 |
| deep, vol hidden | 0.165 / 1.76 | 0.616 / 2.29 |
| deep, vol as state | **0.155 / 1.66** | **0.608 / 2.24** |

Hedging only with the stock leaves vol risk unhedged, so every PnL std is ≈ 0.52, against 0.36 under GBM.
Giving the network the variance helps, most visibly in the tail. With costs, both deep hedgers beat
every classical hedger by about 16%.

### Step 8: risk-measure ablation (20 bp costs)
| trained on → | mean–std(1) | entropic(1) | CVaR95 | CVaR99 |
|---|---|---|---|---|
| delta | 0.961 | 0.646 | 1.568 | 2.012 |
| mean–std(1) | **0.870** | 0.535 | 1.416 | 1.843 |
| entropic(1) | 0.901 | **0.522** | 1.473 | 1.886 |
| CVaR95 | 0.924 | 0.563 | **1.294** | **1.562** |

Each network is best on the measure it was trained for. CVaR training buys the thinnest loss tail at
the cost of a worse mean–std score. The choice of loss *is* the choice of strategy.

### Step 9 (extension): a network that outputs a no-trade band (entropic risk, λ = 1)

Step 6 left an open question: the MLP learns smooth partial adjustment, and a Whalley–Wilmott band with one
tuned constant beats it at 5–20 bp. `BandNet` builds the band into the architecture (Imaki et al., 2021): the
network outputs `[lo, hi]` and the holding is the previous holding clamped into it. Same training settings and
test paths as Step 6; 2×2 design to separate the band structure from knowledge of the BS delta.

| cost | delta | W–W band, tuned* | MLP (Step 6) | MLP + delta input | band net, no delta | band net | band net vs delta | turnover MLP → band net |
|---|---|---|---|---|---|---|---|---|
| 0 bp | 0.0670 | – | 0.0696 | 0.0638 | 0.0693 | **0.0635** | −5.2% | 2.74 → 2.70 |
| 5 bp | 0.2092 | 0.1932 | 0.1964 | 0.1916 | 0.1901 | **0.1844** | −11.9% | 2.41 → 2.17 |
| 10 bp | 0.3531 | 0.3015 | 0.3123 | 0.3078 | 0.2958 | **0.2899** | −17.9% | 2.22 → 1.97 |
| 20 bp | 0.6455 | 0.5061 | 0.5224 | 0.5168 | 0.4868 | **0.4807** | −25.5% | 1.97 → 1.76 |
| 50 bp | 1.5599 | 1.0957 | 1.0762 | 1.0706 | 1.0016 | **0.9928** | −36.4% | 1.69 → 1.51 |
| 100 bp | 3.1987 | 2.0895 | 1.9109 | 1.9132 | 1.7908 | **1.7830** | −44.3% | 1.52 → 1.38 |

\*Width scale chosen from eight values on the test paths, so this benchmark is slightly favoured.

- **The band network is best at every cost level.** Against the Step 6 MLP it lowers risk by
  6.1% at 5 bp and 6.7% at 100 bp; against the tuned W–W band by
  4.5% and 14.7%. Every 95% paired-bootstrap interval excludes zero
  (e.g. 20 bp: band net − MLP [−0.0453, −0.0380], band net − W–W tuned [−0.0292, −0.0219]).
- **The structure matters far more than knowing delta.** The band net that must learn everything itself
  already beats both the MLP and the tuned W–W band from 5 bp up; centring the band on BS delta adds a further
  ~0.006–0.009 of risk reduction. Feeding delta to the MLP helps slightly at low cost and not at all at 100 bp.
- **The learned band is about half the theoretical width** (at the money, mid-life: 0.35–0.49 × the
  Whalley–Wilmott half-width), in line with the best scaling found for the classical band, and it sits above
  delta, increasingly so as costs rise (`step9_learned_band.png`).
- At 0 bp the band net and the delta-fed MLP are slightly better than delta itself
  (0.0635 vs 0.0670, interval [−0.0050, −0.0020]): BS delta is not exactly optimal
  under daily rebalancing, and a hedger trained under the real-world measure can also earn a little from the 5% drift.
- Figures: `step9_risk_vs_cost.png`, `step9_learned_band.png`, `step9_sample_path.png`.

### Step 10 (extension): robustness outside the training market (entropic risk, 20 bp)

Hedgers trained in the default market (GBM, σ = 20%, μ = 5%) are tested in markets they never saw. The premium
is always the fair price in the test market, so the numbers are pure hedging risk. Bold marks the best hedger
that needs no retraining for that column (the specialist row is the reference).

**A. Wrong volatility**

| hedger | σ = 10% | σ = 15% | σ = 20% | σ = 25% | σ = 30% | σ = 40% |
|---|---|---|---|---|---|---|
| BS delta, assumes 20% | 0.502 | 0.559 | 0.645 | 0.836 | 1.169 | 2.573 |
| BS delta, true vol | 0.590 | 0.614 | 0.645 | 0.700 | 0.750 | 0.895 |
| W–W band, true vol (×0.5) | 0.400 | 0.452 | 0.506 | 0.576 | 0.648 | 0.809 |
| MLP, trained at 20% | 0.417 | 0.470 | 0.522 | 0.620 | 0.788 | 1.527 |
| band net, trained at 20% | 0.402 | 0.437 | **0.481** | 0.585 | 0.807 | 1.773 |
| band net, robust (vol unknown) | 0.443 | 0.510 | 0.554 | 0.583 | 0.626 | 0.916 |
| band net, vol-aware | **0.361** | **0.423** | 0.482 | **0.548** | **0.613** | **0.755** |
| band net, specialist | 0.353 | – | 0.481 | – | 0.612 | 0.753 |

- **Hedgers trained at one volatility fail when the true volatility is higher.** At σ = 40% the 20%-trained
  band net has twice the risk of a delta hedge that knows the true vol (1.77 vs 0.90). It degrades
  gracefully when vol is lower, and at every σ it is still better than BS delta given the same wrong 20%.
- **One vol-aware network replaces the specialists.** Trained on σ ~ U[10%, 40%] and told σ, it is within
  0.2% of the single-σ specialists at 20–40% and 2.4% at 10%, and beats the oracle W–W band at every σ.
- **Robustness without information costs about 15% at the centre.** The robust net (not told σ) beats the
  oracle delta hedge from 10% to 30% and avoids the blow-up at 40% (0.92), but at σ = 20% it gives up
  15% against the specialist (0.554 vs 0.481).

**B. Wrong drift** (σ = 20%)

| hedger | μ = −50% | μ = −20% | μ = +5% | μ = +20% | μ = +50% |
|---|---|---|---|---|---|
| BS delta | 0.567 | 0.612 | 0.645 | 0.661 | 0.676 |
| W–W band (×0.5) | **0.442** | **0.467** | 0.506 | 0.534 | 0.589 |
| MLP | 0.638 | 0.556 | 0.522 | 0.525 | 0.562 |
| band net | 0.574 | 0.507 | **0.481** | **0.483** | **0.515** |

- The band net's edge over the symmetric W–W band depends on the drift direction: it grows with positive
  drift and reverses under negative drift (μ = −20%: band net − W–W [+0.0359, +0.0441]). The learned band,
  which sits above delta (Step 9), carries a directional bias that the theory band does not have.

**C. Jumps** (Merton: 6 jumps/yr, mean −3%, std 5%; total vol 24.6%) and **D. Heston** (the Step 7 test set)

| hedger | Merton jumps | | hedger | Heston |
|---|---|---|---|---|
| BS delta (σ = 20%) | 4.762 | | BS delta, constant vol | 0.767 |
| BS delta (total vol) | 3.816 | | BS delta, current vol | 0.727 |
| W–W band (×0.5) | 4.265 | | W–W band, current vol (×0.5) | 0.586 |
| MLP, GBM-trained | 3.522 | | MLP, GBM-trained | 0.640 |
| band net, GBM-trained | 3.975 | | band net, GBM-trained | 0.597 |
| band net, robust | 2.605 | | Step 7 MLP, Heston-trained, vol as state | 0.608 |
| **band net, Merton-trained** | **1.605** | | **band net, Heston-trained, vol as input** | **0.563** |

- **Jumps break every hedger that has not seen them.** The networks trained at σ = 20% are
  no better, within noise, than a delta hedge using the total volatility; the robust net does better (2.61);
  the Merton-trained band net cuts entropic risk by 58% against the best classical hedger
  (interval [−2.8981, −1.3514]). It does so by accepting a wider PnL (std 1.38 vs 1.06) in
  exchange for a thinner loss tail. Under jumps the entropic risk is dominated by rare paths, so these
  estimates are noisy (GBM-trained band net − delta: [−1.5940, +0.3952]).
- **Stochastic volatility is far more forgiving.** The GBM-trained band net, never shown Heston paths,
  scores 0.597, better than the Heston-trained MLPs of Step 7 (0.616, 0.608). A band net trained on
  Heston with the current vol as input reaches 0.563: 7.4% below Step 7's best and 3.8% below the W–W band
  with current vol ([−0.0265, −0.0187]).
- Figures: `step10_vol_and_drift.png`, `step10_jumps_and_heston.png`.

### Step 11 (extension): a variance swap as a second hedging instrument (Heston, entropic risk)

Step 7's floor comes from variance risk that the stock cannot hedge. Here the hedger may also trade a variance
swap maturing 30 days after the option, valued in closed form under Heston and quoted per unit of vega notional
(worth 10 at 20% vol). `TwoAssetBandNet` outputs one no-trade band per instrument, anchored on the classical
delta–vega hedge. Same Heston test set and premium as Step 7; the swap's cost is a fraction of its value.

| hedger | stock 0 bp, swap 0% | stock 20 bp, swap 0% | stock 20 bp, swap 1% | stock 20 bp, swap 5% |
|---|---|---|---|---|
| BS delta, current vol | 0.157 | 0.727 | 0.727 | 0.727 |
| W–W band, current vol (×0.5) | – | 0.586 | 0.586 | 0.586 |
| band net, stock only | 0.147 | 0.563 | 0.563 | **0.563** |
| classical delta–vega (stock + swap) | 0.090 | 0.681 | 0.722 | 0.885 |
| band net, stock + swap | **0.061** | **0.473** | **0.514** | 0.564 |

- **The floor disappears.** Without costs the PnL std falls from 0.494 (stock only) to 0.388, close to the
  0.36 of the constant-volatility market, and entropic risk falls by 58% (0.147 → 0.061; CVaR99
  1.62 → 1.19). The share of PnL variance explained by realised volatility goes from 0.28 to 0.00
  (`step11_floor.png`).
- **The network beats the classical delta–vega hedge in every scenario**, by 32% without costs
  ([−0.0322, −0.0255]). With costs the classical hedge is worse than not using the swap at all
  (0.681 vs 0.563 for the stock-only band net at 20 bp), because it rebalances both legs every day.
- **The network learns when the second instrument is worth its cost.** With 20 bp on the stock: a free swap
  cuts risk by 16%; a 1% swap by 9%, with swap turnover down from 0.75 to 0.21; at 5% it
  stops trading the swap altogether (turnover 0.000) and matches the stock-only hedger (0.564 vs 0.563).
- Figures: `step11_risk_by_scenario.png`, `step11_floor.png`.

## 5. Known limitations / next steps

- The stochastic-vol benchmark is a minimum-variance delta that uses the BS vega as a proxy for ∂C/∂v.
  An exact Heston delta and vega (from the Fourier price) would be a stronger baseline.
- The variance swap of Step 11 is idealised: it pays continuously integrated variance, has no variance risk
  premium, and its cost is a simple fraction of its value. A listed option priced along the paths would be a
  more realistic second instrument. The delta–vega benchmark uses the BS vega, not the exact Heston one.
- The MLP hedger of Steps 5–8 learns partial adjustment rather than a no-trade band. Step 9 shows this is an
  architectural bias: a band-shaped output fixes it, while feeding the BS delta as an input does not. Steps 7
  and 8 still use the MLP; rerunning them with `BandNet` is a natural next step.
- Why the learned band sits above delta, more so at higher cost, has not been pinned down. Step 10 shows it acts
  as a directional bias: it helps under positive drift and hurts under negative drift.
- Hedgers are only as good as the market they were trained in when the test market has higher volatility or
  jumps (Step 10). Training across a parameter range, with the parameter as an input, removes most of this.
- Only one option and one maturity are covered. The network must be retrained when the contract changes.
