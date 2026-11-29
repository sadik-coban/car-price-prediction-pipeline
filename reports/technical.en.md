# Used Car Price Analysis — Technical Report

## 1. Data and Cleaning Protocol

> All figures in this report cover 4 snapshots between 2026-01-18 and 2026-06-27 and are generated directly from `site_data.json` following the five `lean-notebooks`.

### 1.1 Scope, deduplication, and leakage prevention
Starting from **45,159** TR-plated rows in `cars.duckdb` (**76** non-TR or missing-plate listings are excluded due to differing tax regimes), taking the latest snapshot per listing ID yields **29,988** unique listings (**17,896** BMW, **12,092** Audi; median asking price **₺1.54M**, mean **₺1.87M**).

Five-fold cross-validation (`seed=42`) operates on the deduplicated table so the **10,831** re-scraped listings cannot straddle train/validation folds. Collection boundaries cap asking prices at **₺6.5M** (`10` listings at cap) and vehicle age at **21** years, excluding electric vehicles and SUVs.

### 1.2 Engine range rule and seller-unspecified panels
Listings report engine size (`7,865`) and power (`7,797`) as ranges in roughly a quarter of the sample. Checked against exact-value references of the same car model, engine size sits nearest the **upper bound** (median gap **5.0 cc** vs midpoint **95.5 cc**), while power sits nearest the **midpoint** (**7.0 hp** vs upper **14.0 hp**).

![Engine rule validation: upper bound for cc vs midpoint for hp](figures/en-05-engine-rule.png)

Across body panels, **15.3%** of entries — and **68.2%** of heavy-damage flags — are left *"unspecified"* by sellers (`1,235` listings leave all 13 panels blank), and are treated as original (`0`) by design. Out of **117** raw columns, **53** feed the **25** model features (`14` numeric, `9` categorical, `2` text via `TF-IDF+SVD`), while **63** are excluded as identity, redundant, or co-missing catalog blocks.

## 2. What Drives Price: Market Structure and Hedonic Model

### 2.1 Target transformation and feature dependence
Raw asking price is strongly right-skewed (**1.62**); transforming via `log1p(price)` lowers skewness to **0.28** so relative errors weigh evenly across tiers. Directional Theil's U shows `model` nearly determines `series` (**0.999** vs reverse **0.387**). Clean derived segments replace the portal's corrupt raw `G` tag (`215` mislabelled MPV listings). Among numeric features, the strongest Spearman correlation pairs vehicle age with mileage (**0.736**).

### 2.2 Seven-rung hedonic out-of-fold R² ladder
Across **29,554** complete-engine listings clustered over **735** car models, OOF `log1p(price)` regressions decompose explanatory power:
- Coarse identity only (segment, brand, fuel, transmission): OOF R² **0.38**
- Car model name only: **0.83** · full identity (+ engine + controls): **0.86**
- Condition only (age, km, damage): **0.73** · condition + engine: **0.87**
- Condition + engine + segment control: **0.93** · condition + engine + car model control: **0.96**

Decomposing full OOF R² yields unique condition **0.1049**, unique identity **0.2303**, and shared variance **0.6260**.

![Hedonic out-of-fold R² ladder across seven specifications](figures/en-06-hedonic-ladder.png)

### 2.3 Controlled effects and non-linearities
Within the same car model (centred at 11 years, 181,000 km), controlled associations are **−5.8%** per year of age, **−14.8%** per 100k km, **−12.5%** for heavy damage, **−3.1%** per replaced panel, and **−1.0%** per painted panel. Dropping identity controls shrinks apparent mileage (**−10.2%**) and inflates `+100 hp` to **+50.1%** (confounded with car class), whereas within-model `+100 hp` (**+19.3%**) and `+1 litre` (**+5.97%**) remain noisy because power barely varies inside a model name. Year-dummy steps average **−6.8%**/yr at ages 5–10 vs **−4.7%**/yr at ages 15–20; painted panels taper from **−2.3%** at 1 panel.

![Hedonic effects under segment and car-model controls (95% CI)](figures/en-02-hedonic-effects.png)

## 3. Price Prediction Model and Feature Contribution

### 3.1 Model comparison and comparable-median baselines
Evaluated on the same leak-free 5-fold CV split against laddered median baselines:

| model / baseline | MAE | MedAE | RMSE | MAPE | R² (₺) |
|---|---:|---:|---:|---:|---:|
| LightGBM · TF-IDF+SVD *(served)* | ₺109,776 | ₺75,320 | ₺176,225 | 6.49% | 0.9745 |
| CatBoost · shared matrices (SVD) | ₺110,085 | ₺74,927 | ₺176,130 | 6.44% | 0.9745 |
| CatBoost · native text handling | ₺112,925 | ₺77,660 | ₺178,312 | 6.58% | 0.9739 |
| Comparable median (model+year ladder) | ₺191,224 | ₺130,000 | ₺305,050 | 11.20% | 0.9235 |
| Series+year median baseline | ₺203,621 | ₺142,500 | ₺308,976 | 11.65% | 0.9216 |

LightGBM and CatBoost-SVD tie in practice; LightGBM is served for deterministic CPU training with **258** trees (median of CV early-stopping folds). Across baseline ladder rungs, MAE rises from **₺179K** (exact cell) to **₺559K** (all model years) and **₺1.10M** (global median).

![Comparable median vs LightGBM MAE comparison](figures/en-01-base-vs-model.png)

### 3.2 Brand ablation and 5-group LOFO
Brand alone achieves **8.80%** MAPE; series+model achieves **6.49%**, and adding brand on top moves MAE by just **₺1** (**6.49%**). Dropping each non-overlapping feature group increases OOF RMSE and MAPE by (LOFO):

- **Mileage:** +₺55K · +2.63 pts
- **Age:** +₺46K · +1.50 pts
- **Damage (13 columns):** +₺25K · +1.24 pts
- **Model + series name:** +₺19K · +0.66 pts
- **Engine (hp + cc):** +₺524 · -0.024 pts *(largely redundant with model name)*

![LOFO out-of-fold error increase across five feature groups](figures/en-07-lofo.png)

## 4. Errors, Scale Interval, Hit Probability, and Forward Test

### 4.1 Residual profile and large errors
Out-of-fold log-price R² is **0.9699** with calibration slope **1.0033**; median absolute error is **4.68%** and **80.0%** of predictions fall within ±10%. Across quartiles, `Q1` holds the highest percentage error (**7.0%**) whereas `Q4` carries **38.9%** of total currency error (**₺171K** MAE). Having **73** under-predictions in the top-100 ₺ errors stems from log-to-currency asymmetry rather than bias (symmetric coin-flip expectation **67.8**).

Large errors (`|residual| > 20%`, **4.0%** · `1,208` listings) drop from **19.0%** in single-listing cells (12.0% at 18+ yrs, 19.1% in F/S segments) to **2.9%** at 100+ comparables.

![Percentage and lira error by predicted price quartile](figures/en-03-quartile-error.png)

### 4.2 Cross-calibrated scale interval and ±10% hit probability
A fixed conformal margin (`q = 0.1412`) reaches **89.99%** overall only by under-covering Q1 (**81.0%**) and comparable-less listings (**70.7%**), missing the 90% target by ≥5 pts in **18** input groups. The **scale model** (`k = 2.0874`) holds **90.09%** overall, **89.9%** in Q1, **90.3%** with no comparables, and **0** groups off target, improving interval score (`0.3657` vs `0.4211`) while narrowing **62.4%** of intervals.

![90% interval coverage: single margin vs scale model](figures/en-04-interval-coverage.png)

Derived from the same nested scores, ±10% hit probability is calibrated out-of-fold (mean predicted **78.3%** vs observed **78.3%**, Brier **0.1493**, **12.2%** skill over constant baseline).

![Hit probability reliability curve: OOF vs forward test](figures/en-08-hit-reliability.png)

### 4.3 Single forward test and time boundary (why PSI/drift is excluded)
Trained on **21,099** listings seen up to `2026-03-21` and tested on **8,889** new listings first appearing in `2026-06-27`, MAPE edges from **6.60%** to **6.78%** (`+0.18` pts, 95% cluster CI [0.10, 0.26]), scale coverage reaches **86.8%** (**88.5%** with zero comparables), and observed ±10% hits read **75.1%** vs **79.1%** predicted. Because snapshots are irregular stock dumps sharing overlapping ads, cross-snapshot PSI/KS/EMD mixes market movement with listing survival and composition shift and is therefore excluded in favor of this single clean forward test.

## 5. How the Model Builds a Price: SHAP

### 5.1 Out-of-fold TreeSHAP and grouped shares
All **29,988** listings are explained via exact TreeSHAP from each listing's out-of-fold model (maximum additivity gap `2.8e-11`). Grouped mean |SHAP| shares and typical price multipliers:

- **Age:** share **43.9%** · typical price effect **23.5%**
- **Engine (hp + cc):** share **20.6%** · typical effect **12.3%** *(small under LOFO because model name covers it; SHAP measures reliance inside trained trees)*
- **Mileage:** share **12.9%** · typical effect **7.8%**
- **Model + series name:** share **10.2%** · typical effect **5.5%**
- **Damage (13 columns):** share **6.3%** · typical effect **3.9%**
- **Segment:** share **4.3%** · typical effect **2.4%** · **Brand:** `0.00007` mean |SHAP| (`~0.0%` — all three methods confirm brand carries zero extra signal beyond model name).

![Out-of-fold SHAP feature group shares](figures/en-09-shap-groups.png)

### 5.2 Direction checks, interaction, and model comparison
Spearman monotonicity checks confirm direction: age **-0.99**, mileage **-0.96**, power **0.89**. Between ages 0–2 and 18+, the age component shifts predictions by **3.6×** against a **5.7×** median prediction ratio; in the `150–250k km` band LightGBM penalizes mileage more steeply under age 10 (`-0.030` vs `-0.006`).

![Out-of-fold SHAP beeswarm across all 29,988 listings](figures/en-10-shap-beeswarm.png)

Equally accurate LightGBM and CatBoost (`SVD`) split correlated features differently: LightGBM allocates **43.9%** to age and **12.9%** to mileage vs CatBoost's **30.9%** and **22.1%**. Yet listing-level correlation of their **combined age + mileage contribution** reaches **0.9970** (**54.7%** joint share): individual shares depend on the learner, while their joint contribution stays invariant.

![LightGBM vs CatBoost SHAP group share comparison](figures/en-11-shap-models.png)

### 5.3 Median-error listing waterfall
For the automatically chosen median-residual listing **520i Executive (2016, 216,000 km)**, asking price is **₺1,765,000** and OOF prediction is **₺1,847,627** (`|residual| 4.68%`; base `14.2993`, sum of contributions `+0.1301`).

![SHAP waterfall breakdown for median-error example](figures/en-12-shap-waterfall.png)
