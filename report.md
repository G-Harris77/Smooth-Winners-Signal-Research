# Smooth Winners: A Path-Area Momentum Signal

**BYU Silver Fund: Final Signal Research**
Gavin Harris, with Andrew Swenson, Derek McQuade and Otho Johnson (Battle of the Quants 2026 winning team)

---

## 1. Summary

We take the "smooth winners" signal from the Battle of the Quants 2026 research and test it inside the Silver Fund's optimizer. It buys stocks whose last 6 months went up along a steady path, not in a few jumps.

- **Train (2000–2019):** after removing what the fund's current signals already explain, the signal adds a small, significant edge.
  - Long-only: IR 0.60 (t = 2.63), FF5+Mom alpha 2.9%/yr (t = 2.38).
  - 130/30: IR 0.90 (t = 3.98), FF5+Mom alpha 5.9%/yr (t = 3.86).
- **Test (2020–Sep 2025), run without changes:** the active return stays positive but shrinks.
  - Long-only and 130/30: about 1.3–1.4%/yr each, IR about 0.21, not significant.
- **Combined with the fund's five signals:**
  - Train: helps slightly in 130/30 (IR 0.84 → 0.91) and does nothing long-only.
  - Test: helps in 130/30 (IR 0.05 → 0.15) and costs a little long-only (0.08 → 0.03).
  - None of these differences is statistically significant.

**Conclusion: promising, not proven.** Add the signal to the fund's library at a small weight, mainly in the 130/30 mandate, and monitor it live. Do not over-weight it.

---

## 2. The signal

### 2.1 Intuition

Momentum works, but the path matters. A stock that gained 30% over six months in one news jump behaves differently from one that went up a little every week. Continuous, low-salience gains seem to be underreacted to (compare Da, Gurun & Warachka's "Frog in the Pan"), so smooth winners should keep drifting. Jumpy winners are more likely to be one-off repricings.

### 2.2 Definition

For each stock, at each month-end *t*, over the last 6 months:

1. Take daily log prices. For each month *m* = 1..6, draw a straight line (chord) from the first to the last log price of that month.
2. Path area: `A = Σ_m ∫ |log P_s − chord_m(s)| ds`, the total area between the price path and the monthly chords.
3. Normalize by the size of the move: `NA = A / |6-month log return|`. Low NA means the stock moved in a straight line relative to how far it went.

**Score (version A, "smooth winners 1/0"):**
- Keep the smoothest 20% by NA.
- Among those, take the top 20% by 6-month return. These stocks get 1; all others get 0.

(See `PathAreaSignal.pdf` for the original competition write-up.)

### 2.3 From score to alpha (fund pipeline)

1. Cross-sectional z-score of the raw score each month-end, clipped at ±3.
2. **Orthogonalized version (chosen):** each month-end, regress the z-score cross-sectionally (OLS) on the z-scores of the fund's five current signals: momentum, Barra momentum, reversal, Barra reversal and idiosyncratic vol. Keep the residual, re-z-score and clip at ±3. A stock missing a fund signal gets 0 for that signal.
3. Grinold–Kahn alpha: `α = IC · z · σ_specific`, with IC = 0.05.
4. Mean-variance optimization (`sf_quant` dynamic MVO) at a 5% target tracking error against the fund benchmark.

### 2.4 Constraint sets

| Mandate | Constraints |
|---|---|
| Long-only (fund) | ZeroInvestment, LongOnly, ZeroBeta |
| 130/30 | ZeroInvestment, ZeroBeta, GrossLeverage ≤ 1.6 (total portfolio: ≤130% long, ≤30% short) |

### 2.5 Rebalancing

The signal is formed at month-end. For weekly and daily rebalancing, we hold the month-end z-score and recompute the alpha with that day's σ, beta and benchmark weights over the stocks in that day's universe.

---

## 3. Data

| Item | Detail |
|---|---|
| Source | Silver Fund database via `sf_quant`: daily prices, returns, Barra specific risk, predicted beta, Barra exposures, benchmark weights |
| Universe | Fund estimation universe; price ≥ $5 |
| Factors | Ken French FF5 + Momentum, monthly |
| **Train** | 2000-01 → 2019-12 (first portfolio 2000-06 after the 6-month lookback) |
| **Test** | 2020-01 → 2025-12, touched only once, after choosing the version |
| Data gap | The database has no daily returns from 2025-09-13 to 2025-12-22, so the test effectively ends mid-September 2025 |

---

## 4. Train set results (2000–2019)

### 4.1 Additional predictive ability: FF5 + Momentum

Monthly active returns of the backtests regressed on FF5 + Mom, with Newey-West t-stats (6 lags), 235 months.

| Active portfolio | Alpha (ann.) | t-stat | Mkt-RF | SMB | HML | RMW | CMA | Mom | R² |
|---|---|---|---|---|---|---|---|---|---|
| Long-only, monthly | 2.9% | 2.38 | −0.10 | 0.28 | −0.05 | −0.02 | −0.01 | −0.00 | 0.21 |
| 130/30, monthly | 5.9% | 3.86 | −0.12 | 0.12 | −0.04 | −0.05 | −0.09 | −0.02 | 0.08 |

The alpha survives all six factors. Momentum loading is about zero because the signal is orthogonalized to the fund's momentum signals, so what's left is the *smoothness* part. The SMB tilt in long-only comes from underweighting mega-caps (see §5.1).

![Cumulative active return, train long-only](figures/cum_active_train_longonly.png)

Full tables: `tables/ff_train.csv`, `tables/ff_train_longshort.csv`.

### 4.2 Information coefficient

![Cumulative IC, train](figures/ic_cumulative_train.png)

| Signal | Mean monthly IC | t-stat |
|---|---|---|
| Smooth winners 1/0 (A) | 0.0001 | 0.02 |
| Orthogonalized A | 0.0128 | 2.10 |

The raw 1/0 score's IC is about zero because it is a coarse, top-bucket signal. Its rank correlation with next-month returns across the whole cross-section is weak even though the top bucket earns more. After orthogonalizing, the residual is a continuous score with a significant IC.

### 4.3 Backtests: long-only

| Version | Rebalance | Active ret. | Ex post TE | IR | IR t | Max DD | Turnover/yr |
|---|---|---|---|---|---|---|---|
| A | Monthly | 2.8% | 5.1% | 0.55 | 2.44 | −20.3% | 6.5× |
| A | Weekly | 3.2% | 5.0% | 0.64 | 2.81 | −21.6% | 9.9× |
| A | Daily | 2.7% | 4.9% | 0.55 | 2.44 | −18.6% | 16.7× |
| **Orth** | **Monthly** | **3.0%** | **5.1%** | **0.60** | **2.63** | **−19.6%** | **6.4×** |
| Orth | Weekly | 3.2% | 5.0% | 0.65 | 2.88 | −21.1% | 9.8× |
| Orth | Daily | 2.8% | 4.9% | 0.57 | 2.53 | −18.2% | 16.5× |

### 4.4 Backtests: 130/30

| Version | Rebalance | Active ret. | Ex post TE | IR | IR t | Max DD | Turnover/yr |
|---|---|---|---|---|---|---|---|
| A | Monthly | 3.7% | 5.7% | 0.66 | 2.90 | −23.0% | 10.3× |
| A | Weekly | 3.7% | 5.5% | 0.68 | 2.99 | −26.5% | 15.5× |
| A | Daily | 3.0% | 5.4% | 0.55 | 2.45 | −24.2% | 25.7× |
| **Orth** | **Monthly** | **5.0%** | **5.6%** | **0.90** | **3.98** | **−18.2%** | **9.8×** |
| Orth | Weekly | 4.7% | 5.5% | 0.86 | 3.79 | −23.5% | 14.0× |
| Orth | Daily | 4.3% | 5.5% | 0.80 | 3.52 | −20.2% | 21.3× |

![Cumulative active return, train 130/30](figures/cum_active_train_longshort.png)

Definitions: active return = mean daily active return × 252; ex post TE = std of daily active return × √252; IR = active return / TE; max DD is measured on cumulative active log return; turnover = Σ ½·|Δw| per year (one-way).

### 4.5 Version choice

**Chosen: orthogonalized A, monthly rebalance.**
- It has the best or near-best IR in both mandates, the only significant IC, and the lowest turnover.
- Weekly adds about 0.05 IR long-only but about 50% more turnover. Daily is worse in every case: the signal is monthly, so faster rebalancing only re-trades on changes in risk.
- Orthogonalizing means the signal gets credit only for information the fund doesn't already have.

---

## 5. Test set results (2020 – Sep 2025)

These were run once, with no changes after looking at them.

| Mandate | Rebalance | Active ret. | Ex post TE | IR | IR t | Max DD | Turnover/yr |
|---|---|---|---|---|---|---|---|
| Long-only | **Monthly** | **1.3%** | **6.4%** | **0.21** | **0.49** | **−13.5%** | **6.0×** |
| Long-only | Weekly | 0.1% | 6.2% | 0.02 | 0.06 | −14.0% | 9.3× |
| Long-only | Daily | 0.6% | 6.0% | 0.10 | 0.25 | −13.3% | 16.5× |
| 130/30 | **Monthly** | **1.4%** | **6.6%** | **0.21** | **0.49** | **−11.5%** | **9.1×** |
| 130/30 | Weekly | −0.2% | 6.4% | −0.03 | −0.07 | −15.3% | 12.8× |
| 130/30 | Daily | 0.8% | 6.3% | 0.12 | 0.29 | −12.4% | 19.9× |

![Cumulative active return, test](figures/cum_active_test.png)

- The chosen version (monthly) stays positive but is much weaker than in train and not significant. Six years is short: an IR of 0.6 would need about 11 years to reach t = 2.
- Monthly beats weekly and daily again, which matches the train ranking.
- The test period's mega-cap tech rally worked against the signal's tilt; see §5.1.

### 5.1 Major positions (test, long-only, monthly)

Average active weight over the test period:

| Overweights | Avg active wt. | | Underweights | Avg active wt. |
|---|---|---|---|---|
| BRK.B (Berkshire Hathaway) | +2.36% | | MSFT (Microsoft) | −1.63% |
| PG (Procter & Gamble) | +1.84% | | AAPL (Apple) | underweight |
| PEP (PepsiCo) | +1.75% | | AMZN (Amazon) | underweight |
| JNJ (Johnson & Johnson) | +1.32% | | META, TSLA, GOOG/GOOGL, NVDA | underweight |
| DUK, UPS, VZ, VRSN | +0.5–0.65% | | | |

The portfolio holds steady, low-vol compounders and runs short of the jumpy mega-cap tech names. That's what the signal is designed to do, and it explains much of the weak 2020–2023 test performance. Full lists: `tables/positions_*.csv`.

### 5.2 Factor exposures

![Barra exposures, test](figures/exposures_test.png)

All average Barra style exposures are within ±0.01 standard deviations, and industry exposures are near zero. The optimizer neutralizes them, so the active return is not a disguised style bet. Full list: `tables/exposures_test.csv`.

---

## 6. Combination with the fund's existing signals

An equal-alpha combination: the fund's five signals (momentum, Barra momentum, reversal, Barra reversal, ivol) versus the same five plus orthogonalized smooth winners, each at an equal alpha weight. Monthly rebalance, same constraints.

| Period | Mandate | Fund 5: IR | Fund 5 + ours: IR | Diff. in active ret. | t |
|---|---|---|---|---|---|
| Train | Long-only | 0.29 | 0.30 | +0.02% | 0.03 |
| Train | 130/30 | 0.84 | 0.91 | +0.36% | 0.64 |
| Test | Long-only | 0.08 | 0.03 | −0.33% | −0.30 |
| Test | 130/30 | 0.05 | 0.15 | +0.83% | 0.81 |

![Combination, train](figures/cum_active_combo_train.png)
![Combination, test](figures/cum_active_combo.png)

- At one-sixth of the alpha, our signal changes the combined alpha only a little: the combined alphas with and without it are 0.96 correlated.
- The effect is consistently positive in 130/30, where the optimizer can also act on the signal's short side. Long-only it is noise.
- None of the differences is significant.

---

## 7. Additional research (appendix)

- **Smoothness alone (NA only, no return filter).** It looked strong (IR 0.63), but most of that came from the fund's existing signals. After orthogonalizing on ivol, IR fell to 0.38; on all of the fund's signals, to 0.21. The conditional NA score is −0.51 correlated with specific risk: smooth stocks are low-vol stocks. Figures: `figures/A3_na_volatility.png`, `figures/A4_na_cond_orth.png`.
- **Smooth reversal.** The same path-area idea applied to 1-month reversal (FF5 + Mom, train):

| Reversal variant | Alpha (ann.) | t-stat |
|---|---|---|
| Plain 1-month reversal | 2.6% | 1.99 |
| Smooth losers | 3.8% | 2.76 |
| Jumpy losers | −1.6% | −1.45 |

Smooth losers reverse, while jumpy losers (news-driven drops) don't. This is a candidate for future research. Figures: `figures/A1_reversal_heatmap.png`, `figures/A2_reversal_backtests.png`.

- **Uncapped long-short.** Without a gross-leverage cap, the long-short optimizer levered to about 5× gross. Its high IR was mostly extra risk, not alpha, which is why all long-short results here use the 130/30 cap.

---

## 8. Caveats

1. **The test is not fully unseen.** The signal's definition was fixed at the competition, before this project. But during the competition and early fund testing we saw full-sample results that included post-2019 data. The train/test split was enforced strictly for every choice made in this report: version, rebalance frequency and constraints.
2. **Edges fade after 2010.** Like most price-based signals, the edge is concentrated before 2010. The 2010–2019 train results and the test results are both weaker.
3. **Turnover and costs.** 6–10× one-way turnover a year is significant. Backtests are before transaction costs, though the fund can trade with limit orders.
4. **Short test window.** About 5.7 years, ending at the database gap in September 2025.
5. **Concentrated tilt.** The signal ends up underweighting mega-cap tech in a period when mega-cap tech led the market. That's a risk to watch, not something to fix after the fact.

---

## 9. Conclusion and recommendation

The smooth-winners signal carries information beyond the fund's current signals and FF5 + Momentum in the train period. Out of sample it stayed positive but weak, and adding it to the fund's combination helped only in 130/30.

**Recommendation:**
- Add orthogonalized smooth winners to the signal library with **monthly** rebalancing.
- Let the fund's combination research size it, at a small weight, mainly in the 130/30 mandate.
- Monitor it live before giving it more weight.

---

## 10. Reproducing the results

Code is in `code/`. It runs on BYU's supercomputer with the Silver Fund `sf-quant` environment and database access; data files are not included. Backtests run as SLURM arrays, one task per year.

```bash
# environment
module load python
source ../sf-quant/.venv/bin/activate      # .env must define ROOT and DATABASE
export BYU_EMAIL=<netid>@byu.edu

# 1. month-end signals and alphas
python build_alphas.py                                   # smooth_winner (version A)
python compare_signals.py --signal smooth_winner \
    --against momentum barra_momentum reversal barra_reversal ivol   # orthogonalized version

# 2. hold month-end z at monthly/weekly/daily, split train/test
python build_freq.py <month-end alpha file> --name sw_orth --period train
python build_freq.py <month-end alpha file> --name sw_orth --period test

# 3. backtests (fund = long-only, longshort = 130/30)
python submit_alpha.py data/alphas_sw_orth_monthly_train.parquet --constraints fund
python submit_alpha.py data/alphas_sw_orth_monthly_train.parquet --constraints longshort

# 4. reports, IC, FF5+Mom, positions, combination
python report.py --runs '_train_.*_fund' --start 2000-01-01 --end 2019-12-31 --tag train_longonly
python ic_ff.py --orth <orth alpha file> --active results/daily_train_longonly.parquet
python combine.py data/alphas_sw_orth_monthly_test.parquet --name sw_orth
python positions.py --runs sw_orth_monthly_test_fund sw_orth_monthly_test_longshort
python appendix_plots.py
```

### File map

| Path | Contents |
|---|---|
| `report.md` | This report |
| `PathAreaSignal.pdf` | Original Battle of the Quants write-up |
| `code/signals.py` | Path area, NA, 1/0 score, z-score and alpha |
| `code/build_alphas.py`, `build_freq.py` | Alpha files by version, frequency and period |
| `code/compare_signals.py` | Correlations and cross-sectional orthogonalization |
| `code/submit.py`, `submit_alpha.py` | SLURM backtest submission and constraint sets |
| `code/report.py` | IR, TE, active return, max DD, turnover |
| `code/ic_ff.py` | IC and FF5 + Mom regressions |
| `code/combine.py`, `positions.py` | Fund combination, positions and Barra exposures |
| `code/reversal*.py`, `na_only.py`, `appendix_plots.py` | Appendix research |
| `figures/` | All charts |
| `tables/` | All result tables (CSV) |
