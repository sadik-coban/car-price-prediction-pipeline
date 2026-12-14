# Used car market analysis: decision note

## 1. Summary and decision

**For:** the pricing team and the dealership. **Decision:** the prediction model can be the primary reference in a pricing tool, provided it is not used unassisted on cheap cars (estimated below ₺1.15M), cars without comparables, older cars (18+ years) or luxury/sports tiers. **Gain:** **~₺81K** less error per car than the comparable median for the same model and year. **Limit:** it estimates the **asking price**, not the negotiated sale price.

> Figures in this note cover **29,988** unique BMW and Audi car listings collected across 4 snapshots between 2026-01-18 and 2026-06-27 (median asking price **₺1.54M**).

## 2. How much value does the model add?

A dealer-style **comparable median** looking up the same car model and year misses by **₺191K** on average, whereas the prediction model misses by **₺110K**, a **43% lower error** (**₺81K** per car, or **~₺8M** across a 100-car inventory). Even when restricted to listings that have comparables in their exact model-year cell within the training folds (97.5%), the comparable median misses by **₺179K** versus **₺106K** for the model (**41%** less error, **₺73K** per car).

When no comparable exists, the simple rule breaks down sharply: average error jumps from **₺179K** in the model-year cell to **₺559K** on all years of the car model, and **₺1.10M** on the whole market. The prediction model closes much of that gap by reading mileage, age, and damage alongside vehicle identity.

![Average error comparison: comparable median vs prediction model](figures/en-01-base-vs-model.png)

## 3. What separates asking prices within a car model?

**Within the same car model**, across 29,554 listings with complete engine data and with other recorded features held fixed, controlled asking-price differences are as follows (for age and mileage, at the typical car of 11 years and 181,000 km):

| feature | price difference |
|---|---:|
| age (+1 year, at typical car) | −5.8% |
| mileage (+100k km, at typical car) | −14.8% |
| heavy damage record | −12.5% |
| changed panel (per panel) | −3.1% |
| painted panel (per panel) | −1.0% |

These figures measure **controlled associations**, not causal effects: listings of the same car model with higher age, mileage, or recorded damage are listed below similar cars by these amounts. For painted panels, the first panel brings the largest drop (−2.3%); later panels add less, and the total difference reaches −7.0% at five or more painted panels. For changed panels, the difference grows roughly linearly with the number of panels.

Once series and car model name are known, brand adds no new information: adding it moves the average error by only ₺1, because the brand is already part of the model name.

![Controlled hedonic price differences under segment and car-model controls](figures/en-02-hedonic-effects.png)

## 4. Where not to rely on a point estimate alone

Across all listings, median error is **4.68%** and **80.0%** of listings fall within ±10% of the asking price, yet risk shifts sharply across price tiers and comparable density:

- **Percentage error is largest on cheap cars:** median error is **6.9%** in the cheapest quartile (below ₺1.15M) and **3.5%** in the costliest quartile (above ₺2.26M).
- **Lira error is largest on expensive cars:** **38.9%** of total lira error sits in the top quartile (average error **₺171K** vs **₺77K** in the bottom quartile).
- **Large errors (beyond ±20%) spike as comparables thin out:** against **4.0%** overall, the large-error rate rises to **19.0%** in single-listing (no-comparable) model-year cells, **12.0%** for 18+ year cars, and **19.1%** for luxury/sports (F/S) cars, while falling to **2.9%** when 100+ comparables exist.

![Percentage and lira error by predicted price quartile](figures/en-03-quartile-error.png)

![Fewer comparables, larger error: median error per car model](figures/en-17-n-vs-error.png)

## 5. A scale interval and a confidence score instead of a single number

Pricing mistakes hurt in both directions: over-estimating risks overpaying, while under-estimating leaves money on the table. The **fixed margin** applies the same band to the whole market (−13.2% / +15.2%). It reaches 90% coverage overall, but only by being too wide in the top price quartile; coverage drops to **81.0%** in the cheapest quartile and **70.7%** on cars with no training-fold comparables.

The **vehicle-adaptive scale interval** narrows or widens the band according to expected uncertainty:
- Holds coverage at **~90%** in every price quartile in-period (**89.9%** in the cheapest quartile, **90.3%** on listings with no training-fold comparables).
- Gives a narrower band than the fixed margin on **62.4%** of listings (median width **24.7%**).
- Comes with a **±10% hit probability**, calibrated on in-period out-of-fold (OOF) predictions and shown as an **"N out of 10"** confidence score (N is the probability times 10, rounded down, at most 9). For each car, the model compares the ±10% tolerance with its expected error; the share of past listings that stayed below that ratio gives the hit probability. Listings scored `9 out of 10` land within ±10% **94.2%** of the time, against **57.1%** for `5 out of 10`.

Trained on earlier snapshots and tested on listings that first appear in a later snapshot (8,889 cars), the model's mean percentage error on those listings edges up slightly, from **6.60%** (OOF) to **6.78%** (forward test), and scale interval coverage dips to **86.8%** (**88.6%** on new listings with no comparables in the training set). On these fresh listings, the confidence score also runs slightly optimistic: the model's per-car ±10% hit estimates average **79.1%**, while **75.1%** of the listings actually land within ±10%. Read the "N out of 10" score on fresh listings with a small margin of caution.

![90% interval coverage: fixed margin vs vehicle-adaptive scale interval](figures/en-04-interval-coverage.png)

## 6. What to do and what this model does not give

### What to do
- **Use as the starting price:** On well-covered BMW and Audi stock (20+ comparables), use the prediction model instead of manual comparable lookups.
- **Read it with the interval and the "N out of 10" score:** Send low-price, 18+ year, F/S segment, or zero-comparable cars to manual pricing review, especially when the interval widens or the score falls to `5 out of 10` or below.
- **Monitor new snapshots and retrain as needed:** The model does not use time as a feature; as new snapshots arrive, track error and coverage on fresh listings and retrain if the drift grows.

### What this model does not give
- **Transaction prices:** It estimates asking prices; the actual sale may close lower after negotiation.
- **Causal prescriptions:** Controlled associations reflect listing differences, not causal interventions.
- **Damage severity or undisclosed damage:** The listing form records only a state for each panel (original, locally painted, painted, changed); it has no field for how large the damage on that panel was. Blank or unspecified panel answers (15.3%) count as original. The heavy-damage field is blank or unspecified on 68.2% of listings, and those listings are treated as "no heavy damage", so the heavy-damage difference in the table rests on the listings that fill the field.
- **Unlisted trims, options, or modifications:** Trim cues in the model name (M Sport, S Line, etc.) are captured; options mentioned only in free text and aftermarket changes stay unseen unless the structured form records them.
- **Brands beyond BMW and Audi:** Scope covers 29,988 deduplicated TR-plated BMW and Audi listings (from 45,159 raw snapshot rows; price cap ₺6.5M).
