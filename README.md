# Offline RL for trade exit timing (Cal-QL / CQL) and supervised exit variants

## What it is

An experiment from February 2026 on NQ (E-mini Nasdaq-100) futures. Entries came from a LightGBM direction score; the question was whether a learned policy could decide **when to exit** better than a fixed holding time. A diagnostic run had shown that a fixed 5-minute exit captured only a small part of the favourable move that trades reached.

I tried, in order:

1. Offline reinforcement learning with Cal-QL (conservative Q-learning with a calibration bound), state including a Mamba hidden state.
2. Supervised exit classifiers (LightGBM) trained to recognise the peak of a trade's profit path, in several variants.
3. Fixed hold-time grids and score-conditional exits as baselines.

A separate script applies the same Cal-QL code to exiting the legs of an options-style straddle position.

The honest outcome: **the RL agents failed**, the supervised exits mostly learned "hold to the time limit", and none of it amounts to a validated or tradable edge.

## Architecture

- **Cal-QL agent** (`scripts/step4_exit_rl.py`, earlier version `scripts/step4_calql_rl.py`; shared implementation for the straddle case in `src/straddle/calql.py`): twin Q-networks, each an MLP `state -> 256 -> 256 -> n_actions` with ReLU, target networks with soft update (tau 0.005), a discrete-action policy network with an entropy term, and a CQL log-sum-exp penalty that is clamped at zero in the Cal-QL style so it cannot push Q-values below the data action. Actions: HOLD or EXIT. In `step4_exit_rl.py`: decisions every 30 s, minimum hold 1 minute, maximum hold 20 minutes. Reward: realised PnL in ticks at exit minus a 2-tick round-trip cost, plus a small per-step holding cost.
- **State** (77 dimensions in `step4_exit_rl.py`): unrealised PnL, its velocity and acceleration, time in trade, the current LightGBM score, the 64-dim last hidden state of a small Mamba-1 sequence model (the from-scratch model in `scripts/step3_mamba_vs_lgbm.py`, retrained per fold), volatility ratio, order-flow imbalance in the trade direction, spread, time of day, direction, maximum favourable and adverse excursion so far, and entry confidence. The earlier `step4_calql_rl.py` used five regime features instead of some of these.
- **Offline data**: trajectories collected on the training and validation days of each fold under mixed behaviour policies (fixed holds of several lengths, profit-target and stop rules, and random exits with probability 0.20, 0.35 or 0.50 per step), so both actions appear in the data.
- **Supervised exits** (`step4_exit_lean.py`, `step4_exit_variants.py`): LightGBM classifiers. Label EXIT = 1 when the current PnL is within 1 tick of the best PnL still to come. Variant A drops the time features, B regresses the remaining upside, C only exits losing trades. `step4_exit_supervised.py` is the same idea with Mamba features (too slow to run in full).
- **Straddle case** (`scripts/run_phase4_rl.py`, `src/straddle/rl_env.py`): 60-dim state, 4 actions (hold, exit both legs, exit long leg, exit short leg).
- **Walk-forward**: 16 training days, 4 validation days, 5 test days, 21 folds from 2025-09-29 to 2026-02-24. The LightGBM entry model and threshold are refitted in every fold.

## What I ran and what happened

**Cal-QL exit agent: failed.** From the project's own log of the overnight run (summarised here; that note is not included): Q(HOLD) was strongly overestimated (about 2.83, equal to 238 ticks, against Q(EXIT) near -0.08). Without the CQL penalty, bootstrapping and the max operator inflated Q(HOLD); with the penalty, EXIT was treated as out-of-distribution in early steps, because every behaviour policy holds early. The result was an agent that always held to the maximum, identically in every fold. Discount factors 0.999, 0.97 and 0.95 and CQL weights 1.0, 0.1 and 0.0 all failed the same way. My diagnosis at the time: off-policy Q-learning with a sparse terminal reward and a hold/exit action set is badly suited to this problem.

An earlier version (`step4_calql_rl.py`, `results/step4_results.json`) reports RL +24,504 ticks over 2,850 trades against +15,075 for a fixed 7-minute exit. I do not count that result: in that version the LightGBM entry model was trained on the training and validation days and its threshold was then chosen on the same validation days, and the two arms did not trade the same entries. `step4_exit_rl.py` was written to fix exactly this (entry model on training days only, threshold on validation days, identical entries for both arms), and under that protocol the agent degenerated as described.

**Straddle Cal-QL: failed its gate.** On 34 out-of-sample days (`results/logs/phase4_straddle_calql.log`), 596 trades each: Cal-QL total -785.5 ticks, profit factor 0.73, daily Sharpe -0.32, win rate 19%; the fixed bracket on the same entries +537.4 ticks, profit factor 1.38. Gate: FAIL.

**Supervised exits: worked only as "hold longer".** All on the same 2,825 walk-forward entries (`results/exit_variants_results.json`, `exit_lean_supervised_results.json`), 2-tick cost:

| Exit rule | Total ticks | Sharpe | Avg hold | Max drawdown (ticks) |
|---|---|---|---|---|
| A: classifier without time features | +8,564 | 1.27 | 1,144 s | -9,626 |
| V1: classifier with time features | +5,512 | 0.82 | 1,132 s | about -11,800 |
| B: regression on remaining upside | +4,875 | 0.72 | 1,106 s | -12,404 |
| C: cut losers only | +4,406 | 0.65 | 1,159 s | -12,946 |
| Fixed 6 minutes | +3,414 | 0.85 | 360 s | -6,959 |
| Fixed 5 minutes | +758 | 0.21 | 300 s | -6,192 |

The classifiers held 85-95% of trades to the 19-20 minute limit; the top feature of V1 was time in trade. Variant A's gain over "always hold" came from the roughly 10% of trades it closed early, and it came with 38% more drawdown than the fixed 6-minute rule. The hold-time grid (`results/hold_grid_results.json`) was very noisy: a 17-minute hold gave Sharpe 2.49 while 16 and 19 minutes were negative, which points to regime-dependent noise, not a stable effect. My conclusion then: the exit signal was at best small, and a fixed hold was the sensible choice.

**What happened next.** The entry signal itself did not hold up. In the follow-up robustness test (in the `mamba2-deeplob-teacher-student` repository) the 6-minute-hold strategy with a causal threshold rule lost money (-1,095 ticks, Sharpe -0.23), and with per-fold calibrated thresholds it lost as well (-431 ticks). So every number in the table above sits on top of an entry signal that was not robust. **No tradable edge.**

## Repository layout

```
scripts/step0_mfe_mae_analysis.py    how much of the favourable excursion fixed exits capture
scripts/step4_exit_rl.py             Cal-QL exit agent, clean walk-forward protocol
scripts/step4_calql_rl.py            earlier Cal-QL version (protocol flaw described above)
scripts/step4_exit_lean.py           supervised exit classifier, 21 features
scripts/step4_exit_variants.py       variants A, B, C on identical entries
scripts/step4_exit_supervised.py     supervised exit with Mamba features
scripts/step4_hold_grid.py           fixed hold-time grid
scripts/step4_score_conditional.py   exits conditional on entry-score quartile
scripts/step4_alpha_decay.py         mean PnL path by entry-score quartile
scripts/run_phase4_rl.py             Cal-QL on straddle exits
scripts/step3_mamba_vs_lgbm.py       Mamba-1 model and sequence builder used for the state
src/straddle/calql.py, rl_env.py     Cal-QL trainer, replay buffer, straddle environment
src/straddle/regime.py               HMM regime labels used by the straddle environment
src/features/                        derived features shared by all scripts
results/                             fold-level result JSON files (no per-trade rows) and the straddle log
```

## How to run

Python 3.11, `pip install -r requirements.txt`, a CUDA GPU for the Mamba state.

The scripts import the package `nq_ts_rl_work`. Clone this repository into a folder named `nq_ts_rl_work` and run scripts from its parent, for example `python nq_ts_rl_work/scripts/step4_exit_rl.py`. Inputs are processed per-day `.npz` files under `nq_ts_rl_work/data/processed/` (23 base features at 100 ms, mid prices and labels); the straddle script also needs the volatility-predictor outputs from the original project, which are not included.

Data is **not included**. The project used CME Globex NQ MBO data from Databento, which is licensed and must be obtained from the vendor; the processing pipeline is in the `mamba2-deeplob-teacher-student` repository.

## Limitations

- Results are backtests with a fixed 2-tick round-trip cost and no queue, slippage or latency model.
- About five months of test periods on one instrument; no result here was confirmed on later data.
- The Cal-QL failure may be specific to my state design and reward; I did not try on-policy methods or a continuous stopping formulation.
- Per-fold entry thresholds were calibrated on validation days and checked against reference values from an earlier backtest; fold 19 did not match (0.20 against 0.07).
- `step4_exit_rl.py` did not write its own result file in the copy I have; its outcome above is taken from my run notes.
