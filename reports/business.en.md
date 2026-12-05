# Used Car Market Analysis — Decision Note

## 1. Summary and Decision

**For:** the pricing team and the dealership. **Decision:** the prediction model can serve as the primary reference in a pricing tool, provided it is not used unassisted on cheap cars (estimated below ₺1.15M), cars without comparables, older cars (18+ years) or luxury/sports tiers. **Gain:** **~₺81K** less error per car than a comparable-median rule. **Limit:** it estimates the **asking price**, not the negotiated sale price.

> Figures in this note cover **29,988** unique BMW and Audi car listings collected across 4 snapshots between 2026-01-18 and 2026-06-27 (median asking price **₺1.54M**).

## 2. How Much Value Does the Model Add?

A dealer-style **comparable median** looking up the same car model and year misses by **₺191K** on average, whereas the prediction model misses by **₺110K** — **43% lower error** (**₺81K** per car, or **~₺8M** across a 100-car inventory). Even when restricted to listings that have comparables in their exact model-year cell within the training folds (97.5%), the comparable median misses by **₺179K** versus **₺106K** for the model (**41%** less error, **₺73K** per car).

When no comparable exists, the simple rule breaks down sharply: average error jumps from **₺179K** in the model-year cell to **₺559K** on all years of the car model, and **₺1.10M** on the whole market. The prediction model closes much of that gap by reading mileage, age, and damage alongside vehicle identity.

![Average error comparison: comparable median vs prediction model](figures/en-01-base-vs-model.png)

## 3. What Separates Asking Prices Within a Car Model?

**Within the same car model** (across 29,554 complete-engine listings, holding other recorded features fixed, evaluated at the typical car of 11 years and 181,000 km), controlled asking-price differences are:

| feature | price difference |
|---|---:|
| age (+1 year, at typical car) | −5.8% |
| mileage (+100k km, at typical car) | −14.8% |
| heavy damage record | −12.5% |
| replaced panel (per panel) | −3.1% |
| painted panel (per panel) | −1.0% |

These figures measure **controlled associations**, not causal effects: listings of the same car model with higher age, mileage, or recorded damage are listed below comparable cars by these amounts. For painted panels, the first painted part accounts for the largest drop (−2.3%, tapering to −7.0% for 5+ panels), whereas replaced panels scale nearly linearly.

Brand itself adds virtually no independent pricing signal once series and car model are known (₺1 difference), because the brand name is already embedded in the model identity.

![Controlled hedonic price differences under segment and car-model controls](figures/en-02-hedonic-effects.png)

## 4. Where Not to Rely on a Point Estimate Alone

Across all listings, median error is **4.68%** and **80.0%** fall within ±10% of the asking price, yet error profiles shift sharply across price tiers and comparable density:

- **Percentage error is largest on cheap cars:** median absolute error is **6.9%** in the cheapest quartile (below ₺1.15M) compared to **3.5%** in the costliest quartile (above ₺2.26M).
- **Currency error is largest on expensive cars:** **38.9%** of total ₺ error sits in the top quartile (average error **₺171K** vs **₺77K** in the bottom quartile).
- **Large error rates (±20%+) spike in sparse niches:** compared to **4.0%** overall, large error rates rise to **19.0%** in single-listing model-year cells, **12.0%** for 18+ year cars, and **19.1%** for luxury/sports (F/S) cars, while falling to **2.9%** when 100+ comparables exist.

![Percentage and lira error by predicted price quartile](figures/en-03-quartile-error.png)

![Fewer comparables, larger error — median error per car model](figures/en-17-n-vs-error.png)

## 5. Why We Pair an Adaptive Range with a Confidence Score

Pricing mistakes hurt in both directions: over-estimating risks overpaying, while under-estimating leaves money on the table. A legacy **fixed margin** (−13.2% / +15.2%) hit 90% overall only by being too wide in the top price quartile and dropping to **81.0%** in the cheapest quartile and **70.7%** on cars with zero training-fold comparables.

The **vehicle-adaptive scale interval** adjusts width to expected uncertainty:
- Holds **~90%** coverage consistently across price quartiles (**89.9%** in Q1, **90.3%** with zero training-fold comparables in-period).
- Delivers a tighter band than the fixed margin on **62.4%** of listings (median width **24.7%**).
- Pairs the range with an intuitive, in-period calibrated **"N out of 10" (±10% hit confidence)**: listings scored `9 out of 10` hit within ±10% **94.2%** of the time, versus **57.1%** for `5 out of 10`.

When trained on earlier snapshots and tested on unseen later-snapshot listings (8,889 cars), error edges up slightly (same-listing OOF **6.60%** → forward **6.78%**) and interval coverage dips to **86.8%** (**88.6%** on new listings with zero training-set comparables).

![90% interval coverage: fixed margin vs vehicle-adaptive scale range](figures/en-04-interval-coverage.png)

## 6. What to Do and What This Model Does Not Give

### What to do
- **Use as the primary baseline:** Replace manual comparable lookups with the prediction model on well-covered (20+ comparables) BMW and Audi stock.
- **Act on the range and "N out of 10" score:** Flag low-price, 18+ year, F/S segment, or zero-comparable cars, especially when the interval widens or confidence falls to `5 out of 10` or below, for manual pricing review.
- **Monitor on new snapshots and retrain as needed:** The model is time-agnostic; as new snapshots arrive, track error and coverage on fresh listings and retrain if degradation widens.

### What this model does not give
- **Transaction prices:** It estimates asking prices before negotiation.
- **Causal prescriptions:** Controlled associations reflect listing differences, not causal interventions.
- **Damage severity or undisclosed panels:** Panel flags treat all paint depths alike and treat blank or unspecified panels (15.3% of answers) as original.
- **Unlisted trims, options, or modifications:** Trim cues in the model name are captured, while free-text-only options or aftermarket changes are unseen unless reflected in structured fields.
- **Brands beyond BMW and Audi:** Scope covers 29,988 deduplicated TR-plated BMW/Audi listings (from 45,159 rows, capped at ₺6.5M).
