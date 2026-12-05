# Technical Glossary

> Türkçe (varsayılan): [glossary.md](glossary.md) · ← [README.en.md](../README.en.md)

Plain-language definitions for the **27** metric, validation, modelling, and interpretability terms used across the [Technical report](../reports/technical.en.md) and [Decision note](../reports/business.en.md).

---

## 1. Error & Accuracy

### MAE (Mean Absolute Error)
The arithmetic mean of `|actual price - prediction|` across all listings. Because it stays in currency units (`₺`), it directly tells you how many lira the model misses per car on average, weighting every `₺1` miss equally.

- **In this report:** LightGBM OOF MAE is `₺109,776` vs `₺191,224` for the comparable-median baseline (`~₺81K` improvement per car).

### MedAE (Median Absolute Error)
The 50th percentile of absolute lira errors across listings. Because a handful of extreme luxury misses cannot pull it upward, it reflects the typical error on an ordinary car.

- **In this report:** LightGBM OOF MedAE is `₺75,320`, meaning half of all listings fall within `₺75K`.

### RMSE (Root Mean Squared Error)
Squares each lira residual before averaging and taking the square root. Because large errors grow quadratically, RMSE highlights tail risk on rare or expensive listings.

- **In this report:** LightGBM OOF RMSE is `₺176,225` compared with `₺305,050` for the comparable-median baseline.

### MAPE (Mean Absolute Percentage Error)
Computes the mean of `|actual - prediction| / actual` across listings. Since `₺80K` is `10%` on an `₺800K` car but `2%` on a `₺4M` car, MAPE compares accuracy fairly across price tiers.

- **In this report:** LightGBM achieves `6.49%` OOF MAPE (vs `11.20%` baseline) and `6.78%` on the forward test.

### R² (Coefficient of Determination)
Measures how much squared error drops compared with always predicting the sample mean. Values near `1.0` indicate strong fit; fallback tiers with severe misses can drop below `0`.

- **In this report:** LightGBM reaches `0.9745` R² in currency space and `0.9699` R² in log-price space.

### Residual (Prediction Error)
The gap between actual asking price and the model prediction (in lira or percent). A positive residual means the listing asked more than predicted; negative means less, while `|residual|` measures magnitude regardless of direction.

- **In this report:** Median `|residual|` is `4.68%`, and `80.0%` of OOF predictions stay within `±10%`.

---

## 2. Data & Statistics

### 5-fold Cross-Validation (CV)
Splits the data into 5 folds, training on 4 and testing on the held-out fold five times. Each fold takes a turn as validation while the remaining four folds fit both the tree model and text encoders from scratch.

- **In this report:** Run on the `29,988` deduplicated listings so repeated snapshots of one listing never split across folds.

### Out-of-Fold (OOF)
Predictions produced for each listing by the 4-fold model that excluded it from training (text encoders fit strictly inside each training fold; LightGBM early stopping monitors the validation fold).

- **In this report:** Except for forward-test curves, reported error bands, interval coverage, reliability curves, and OOF TreeSHAP shares use `29,988` OOF predictions.

### Data Leakage
Occurs when information from the test set leaks into training, artificially inflating accuracy (such as duplicate scrapes landing in both train and validation, or fitting text encoders on the full table). Listing-ID deduplication and inside-fold text pipelines prevent those here (same-car reposts under new listing IDs are not deduplicated).

- **In this report:** Deduplicating `45,159` raw rows down to `29,988` listings keeps the `10,831` multi-scrape listing IDs from splitting across folds.

### Forward Test (Temporal Out-of-Time Test)
Trains the model on earlier snapshots and evaluates strictly on fresh listings appearing in a later snapshot. Nothing from the test snapshot shapes trees, intervals, or scaling parameters.

- **In this report:** Trained on `21,099` listings up to `2026-03-21` and tested on `8,889` fresh listings in `2026-06-27` (`6.78%` MAPE vs `6.60%` OOF on the same listings).

### `log1p` Transform (Natural Log: `ln(1 + price)`)
Because a `₺300K` miss means something very different on a `₺800K` car than on a `₺6M` car, fitting on `ln(1 + price)` dampens high-end leverage and aligns optimization with percentage accuracy.

- **In this report:** Reduces raw price skewness from `1.62` down to `0.28` before the inverse transform (`expm1`, i.e. `e^x - 1`) maps predictions back to lira.

### Skewness
Measures how strongly a distribution stretches toward one tail (`0` is symmetric). High-end luxury and sports outliers pull the price distribution to the right, lifting the mean well above the median.

- **In this report:** Raw asking prices have `1.62` skewness (median `₺1.54M` vs mean `₺1.87M`), dropping to `0.28` on log prices.

### Quartiles (Q1-Q4)
Splits listings into four equal `25%` buckets ordered from lowest (`Q1`) to highest (`Q4`) predicted price. Percentage error peaks in `Q1` while absolute lira error concentrates in `Q4`.

- **In this report:** `Q1` (`< ₺1.15M`) has `6.9%` median error; `Q4` (`> ₺2.26M`) accounts for `38.9%` of total lira error.

### Spearman Correlation (Rank Correlation)
Measures how strongly two variables move monotonically together (`-1` to `+1`) using value ranks rather than raw linear values, making it robust to outliers and curves.

- **In this report:** Age vs mileage is `0.736`; OOF SHAP direction checks yield `-0.99` (age), `-0.96` (mileage), and `+0.89` (power).

### Theil's U (Uncertainty Coefficient)
An asymmetric information-theoretic measure (`0` to `1`) for categorical data. When knowing the first column gives a score near `1.0`, uncertainty in the second column is practically eliminated.

- **In this report:** `Theil's U(series | model)` is `0.999` vs `0.387` in reverse, confirming model names already encode series and brand.

### Cluster Bootstrap & 95% CI
A `95% CI` (confidence interval) summarizes sampling uncertainty so that under repeated sampling with the same procedure, `95%` of constructed intervals are expected to cover the true value. In this report it is built in two ways: model-clustered OLS `t` intervals in the hedonic regression table, and `1,000`-draw **cluster bootstrap** resampling whole car-model clusters for the forward-test MAPE gap.

- **In this report:** Forward-test MAPE change (`+0.18` pts) has a `95%` cluster bootstrap CI of `[0.10, 0.26]`, while hedonic `95%` CIs come from model-clustered OLS `t` intervals.

---

## 3. Model & Features

### Hedonic Regression (Fixed-Effects Price Decomposition)
Decomposes log price into age, mileage, damage, and engine attributes while holding vehicle identity fixed (`within-model` fixed effects). Coefficients measure controlled observational differences rather than causal interventions.

- **In this report:** Within the same model: `-5.8%` per year of age, `-14.8%` per 100k km, and `-12.5%` for heavy damage.

### LightGBM (Light Gradient Boosting Machine)
A fast tree-boosting model that builds trees sequentially to correct earlier residual errors, naturally capturing non-linear patterns and interactions (such as `age x mileage`) across tabular features.

- **In this report:** Selected as the production model (`258` trees, deterministic on CPU) at `₺109,776` MAE and `6.49%` MAPE.

### CatBoost
An alternative gradient-boosted tree family strong on categoricals and text, used to verify that accuracy and joint feature behavior are not artifacts of a single model library.

- **In this report:** CatBoost (`SVD`) scores `6.44%` MAPE / `₺110,085` MAE, effectively tied with LightGBM.

### `TF-IDF + SVD` (Text Vectorization & Dimensionality Reduction)
Converts `model` and `series` text strings into weighted `3-5` character n-grams (`TF-IDF`) compressed into dense numeric components (`SVD`), fit inside each training fold during CV and on all listings for the final served model.

- **In this report:** Fit inside each CV fold to avoid leakage, and refit on all `29,988` listings for the final served model.

### Comparable-Median Baseline
Mimics traditional manual pricing by taking the median price of the same car model and model year, falling back to all years or overall median when sparse. Sets an honest non-ML bar.

- **In this report:** Scores `11.20%` MAPE / `₺191,224` MAE overall vs LightGBM's `6.49%` / `₺109,776` (`43%` error reduction).

### LOFO & Ablation (Leave-One-Feature-Group-Out)
Removes a single feature or feature group (`LOFO`) or adds/removes targeted components (`ablation`) and retrains on the same folds to measure unique predictive signal, revealing how much remaining columns can substitute for the removed feature.

- **In this report:** Dropping mileage raises MAPE by `+2.63` pts, whereas adding brand onto series+model shifts MAE by just `₺1`.

---

## 4. Uncertainty & SHAP

### Brier Score & Skill
Mean squared error (`mean((p - y)²)`) between the model's predicted `±10%` hit probability (`p`, `0-1`) and the realized outcome under the log-symmetric hit threshold (`y = 1` if `|log1p(actual) - log1p(pred)| <= log1p(0.10)`, `0` otherwise); `0` is perfect. Because this log-symmetric bound is slightly tighter on the lower tail than the `±10%` flat percentage band (`80.0%`), the overall OOF hit rate is `78.3%`. Brier skill measures percentage improvement over always predicting the constant `78.3%` base rate.

- **In this report:** OOF Brier score is `0.1493`, delivering `12.2%` skill over a constant `78.3%` baseline.

### Calibration & Reliability Curve
Checks whether predicted values and `±10%` hit probabilities match observed frequencies. On a reliability curve, predicted probability sits on `x` and observed hit rate on `y`; points hugging the ideal 45-degree `y = x` diagonal confirm the confidence scores are well-calibrated.

- **In this report:** OOF mean predicted (`78.3%`) matches observed (`78.3%`); at `9 out of 10`, observed hits reach `94.2%`.

### Scale Model & Conformal Interval
Instead of a fixed margin, a second model uses each car's features (`x`) to predict its expected absolute log error `s(x)` (constrained so more comparables never raise uncertainty) and multiplies by a cross-calibrated multiplier `k` (half-width `= k × s(x)`) so risky listings get wider bands and routine ones stay narrow.

- **In this report:** With `k = 2.0874`, hits `90.09%` coverage overall and narrows `62.4%` of intervals compared with fixed margin.

### Interval Coverage & Interval Score
Coverage is the share of prices inside the band; the proper interval score rewards narrow bands while adding a heavy penalty for misses outside the interval (lower is better).

- **In this report:** Scale model lifts `Q1` coverage from `81.0%` to `89.9%` and improves interval score from `0.4211` to `0.3657`.

### SHAP / TreeSHAP (Beeswarm & Waterfall)
Computes exact game-theoretic Shapley attributions on trees. Beeswarms show global direction across all cars, while waterfalls break down one listing step by step; measures model reliance, not causality.

- **In this report:** Computed out-of-fold via exact TreeSHAP for all `29,988` listings; max sum-to-prediction difference (additivity gap) is `2.8e-11` (virtually zero).
