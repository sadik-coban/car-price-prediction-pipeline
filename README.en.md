# Used car price analysis: from data to report

> Türkçe (varsayılan): [README.md](README.md)

This repository contains the end-to-end analysis, modelling, and verification pipeline from scraped second-hand BMW and Audi listings to bilingual technical and decision reports.

**Golden rule:** No data figure is ever hand-written. Headline numbers in the notebooks are locked under [`tests/baselines/`](tests/baselines/), and every number in the rendered reports is read from [`reports/site_data.json`](reports/site_data.json), which is computed directly from `notebooks/lib/*`. The only deliberate exception is example annotations whose dynamically computed comparisons come from the data ([docs/decisions.en.md](docs/decisions.en.md)).

---

## Key results

- **Accuracy vs baseline (`29,988` deduplicated BMW/Audi listings, 5-fold OOF):** LightGBM reaches **`₺109,776` MAE / `6.49%` MAPE / `0.9745` R²**, compared with **`₺191,224` MAE / `11.20%` MAPE** for the comparable-median baseline (`43%` lower error, `~₺81K` per car).
- **Adaptive `90%` interval & confidence score:** The scale model holds **`90.09%`** in-period 5-fold OOF coverage (`89.9%` in `Q1`, `90.3%` with zero comparables), narrows **`62.4%`** of intervals relative to a fixed margin, and pairs with calibrated `±10%` hit probabilities (`N out of 10`, Brier `0.1493`). On the forward test (`8,889` fresh listings), MAPE reads `6.78%` and coverage `86.8%`.
- **Reports & glossary:** [Decision note (EN)](reports/business.en.md) · [Technical report (EN)](reports/technical.en.md) · [Karar notu (TR)](reports/business.tr.md) · [Teknik rapor (TR)](reports/technical.tr.md) · [Technical glossary](docs/glossary.en.md)

![Comparable median vs LightGBM MAE comparison](reports/figures/en-01-base-vs-model.png)

---

## The chain

```text
scraper/ -> data/raw/{audi,bmw}/<date>/details.jsonl
  |- db/build_duckdb.py (<- db/dblib/process_for_db.py) -> data/cars.duckdb (semi-raw)
  |    |- notebooks/1..5.py (<- notebooks/lib/*)
  |    |    |- tools/build_notebooks.py -> notebooks/1..5.ipynb (gated vs tests/baselines/*.json)
  |    |    |- tools/build_site_data.py -> reports/site_data.json + reports/figures/{tr,en}-01..19-*.png
  |    |    `- tools/build_reports.py (<- reports/templates/{business,technical}.yaml)
  |    |         -> reports/business.{tr,en}.md · reports/technical.{tr,en}.md
  |    `- db/build_gold_db.py (<- db/gold_rules.json) -> data/cars_gold.duckdb (API contract)
  |         `- db/publish_data_to_s3.py -> S3 "data/cars.duckdb"
```

---

## How to run

```powershell
# 0) environment (at repo root)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-pipeline.txt
pip install -r requirements-dev.txt

# 1) database build & S3 publish (optional, when new raw snapshots exist)
python db/build_duckdb.py
python db/build_gold_db.py
python db/publish_data_to_s3.py --dry-run

# 2) execute / check all five Jupytext notebooks in a fresh kernel
python tools/build_notebooks.py
python tools/build_notebooks.py 1_data_and_cleaning
python tools/build_notebooks.py --check
python tools/build_notebooks.py --accept "<reason>"

# 3) regenerate site_data.json, 38 figures (19 TR + 19 EN), and bilingual reports
python tools/build_site_data.py
python tools/build_site_data.py --skip-figures
python tools/build_reports.py

# 4) verification gate (must exit 0)
python tools/verify.py              # fast gate (~30 s; db/, lib/, notebook & report freshness)
python tools/verify.py --data       # includes real-data (data/) and prose sentence tests
```

> **Windows note:** Scripts and notebooks print Turkish characters. When redirecting output to a file, set `PYTHONIOENCODING=utf-8 PYTHONUTF8=1` to avoid cp1252 `UnicodeEncodeError`.

---

## Notebooks

Each notebook is authored as a Jupytext `percent`-format Python script (`notebooks/<name>.py`) and executed into `notebooks/<name>.ipynb` with saved outputs. Edits are authored in `.py` sources; `tools/build_notebooks.py` executes them cleanly and updates `.ipynb`. Notebook prose is in Turkish.

| # | notebook | scope |
|---|---|---|
| 1 | [notebooks/1_data_and_cleaning.ipynb](notebooks/1_data_and_cleaning.ipynb) | Loading, deduplication, plate scope, collection filters, engine interval rule, unspecified panels, missingness taxonomy |
| 2 | [notebooks/2_what_drives_price.ipynb](notebooks/2_what_drives_price.ipynb) | Feature dependence, segment derivation, log-price target, market distributions, hedonic regression |
| 3 | [notebooks/3_price_model.ipynb](notebooks/3_price_model.ipynb) | Model comparison, simple baselines, brand ablation, LOFO feature contribution, final LightGBM model |
| 4 | [notebooks/4_errors_and_interval.ipynb](notebooks/4_errors_and_interval.ipynb) | Residuals, large errors, vehicle-adaptive 90% interval, hit probability, served interval, forward test |
| 5 | [notebooks/5_shap.ipynb](notebooks/5_shap.ipynb) | Out-of-fold SHAP values, single-listing waterfall, feature shares, dependence curves, LightGBM vs CatBoost |

---

## Verification gate

[`tools/verify.py`](tools/verify.py) is the single command that decides whether a change is done (`0` exit code required):

- **Fast layer (`python tools/verify.py`):** Runs `tests/db/`, `tests/scraper/`, `tests/lib/`, `tests/notebooks/` (verifies embedded SHA-256 digests against `.py`/`lib/` sources and checks literal column values against [`db/observed_values.json`](db/observed_values.json)), and `tests/reports/` (verifies `reports/site_data.json`, YAML templates, and rendered markdown parity and privacy).
- **Data layer (`python tools/verify.py --data`):** Also runs `data`-marked tests against `data/raw` and `data/cars.duckdb`, including qualitative sentence tests for all five notebooks (`tests/lib/test_real_data_*.py`).

When a deliberate analysis change moves headline numbers, accept the updated baseline via `python tools/build_notebooks.py --accept "<reason>"`, then regenerate [`tools/build_site_data.py`](tools/build_site_data.py) and [`tools/build_reports.py`](tools/build_reports.py).

---

## Documents

- Reports: [Decision note (EN)](reports/business.en.md) · [Technical report (EN)](reports/technical.en.md) · [Karar notu (TR)](reports/business.tr.md) · [Teknik rapor (TR)](reports/technical.tr.md)
- [Database notes](docs/database.en.md) ([Türkçe](docs/database.md)): semi-raw `cars.duckdb`, observed-values register, and the `cars_gold.duckdb` API contract
- [Decisions and limits](docs/decisions.en.md) ([Türkçe](docs/decisions.md)): methodology choices, privacy boundaries, and historical audit log
- [Notebook weaknesses and open points](docs/notebook-weaknesses.md) (Turkish): known limitations, test coverage, and closed items
- [Technical glossary](docs/glossary.en.md) ([Türkçe](docs/glossary.md)): plain-language definitions for 27 core metric, modelling, calibration, and SHAP terms used across the reports
- [Backlog ideas](backlog/ideas.md): future improvements intentionally left outside the current scope

---

## Contents

| path | description |
|---|---|
| `scraper/` | Tracks `collection_config.json` and `collection.py` used during local collection (crawler scripts themselves are not published in this repo) |
| `db/` | `build_duckdb.py` (raw JSONL -> semi-raw `data/cars.duckdb`), `build_gold_db.py` (`gold_rules.json` -> API-ready `data/cars_gold.duckdb`), `publish_data_to_s3.py`, `observed_values.json`, and `db/dblib/` helpers |
| `notebooks/` | Five Jupytext Python sources (`1..5.py`), executed notebooks (`1..5.ipynb`), and shared calculation library (`notebooks/lib/`) |
| `tools/` | `build_notebooks.py`, `build_site_data.py`, `build_reports.py`, `verify.py`, and `observed_values.py` |
| `reports/` | YAML templates (`reports/templates/`), generated `site_data.json`, 38 figures (`reports/figures/{tr,en}-01..19-*.png`), and `business.{tr,en}.md` / `technical.{tr,en}.md` |
| `tests/` | `db/`, `scraper/`, `lib/`, `notebooks/`, `reports/` test suites plus `baselines/*.json` headline baselines |
| `docs/` · `backlog/` | Database and decision docs, notebook weaknesses register, and future ideas |

### Excluded from git (`.gitignore`)

- `data/`: Raw snapshots, `cars.duckdb`, `cars_gold.duckdb`, model/OOF caches, and heavy artifacts (ignored with root-anchored `/data/`).
- `archive/`: Legacy backups, experiments, frozen outputs, completed plans (`plans-completed/`), and withdrawn plans (`plans-withdrawn/`). Index: `archive/README.md`.
- `.claude/`, `.env`, `.venv/`, `.venv-tool/`: Local environments, secrets, and agent configuration.
