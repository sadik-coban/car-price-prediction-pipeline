"""
build_site_data.py
Generates clean v2 reports/site_data.json and 38 bilingual PNG figures (19 TR + 19 EN)
directly from notebooks/lib, verified against tests/baselines/*.json.

Usage:
    python tools/build_site_data.py [--out DIR] [--skip-figures]
"""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import patsy  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))

from lib import association, cache, cleaning, data, errors, folds, forward, hedonic, interval, market, missing, model, shap_summary, shap_tools  # noqa: E402

BASELINES_DIR = ROOT / "tests" / "baselines"
DEFAULT_OUT = ROOT / "reports"
SEED = 42

ACCENT = "#047857"
ACCENT_SOFT = "#34d399"
NEUTRAL = "#9a9a92"
MUTED = "#5f5f5a"
AMBER = "#d97706"
BLUE = "#2563eb"

BUSINESS_SLUGS = [
    "01-base-vs-model",
    "02-hedonic-effects",
    "03-quartile-error",
    "17-n-vs-error",
    "04-interval-coverage",
]
TECHNICAL_SLUGS = [
    "05-engine-rule",
    "13-spearman",
    "14-series-segment",
    "06-hedonic-ladder",
    "02-hedonic-effects",
    "01-base-vs-model",
    "07-lofo",
    "16-pred-vs-true",
    "15-error-hist",
    "17-n-vs-error",
    "03-quartile-error",
    "04-interval-coverage",
    "08-hit-reliability",
    "09-shap-groups",
    "10-shap-beeswarm",
    "18-shap-dependence",
    "19-shap-km-age",
    "11-shap-models",
    "12-shap-waterfall",
]

GROUPS_SHAP = {
    "vehicle_age": ["vehicle_age"],
    "gb_mileage": ["gb_mileage"],
    "engine": ["power_hp_val", "engine_cc_val"],
    "damage": [
        "roof_state", "hood_state", "trunk_state",
        "door_changed", "door_painted", "door_local",
        "fender_changed", "fender_painted", "fender_local",
        "bumper_changed", "bumper_painted", "bumper_local",
        "is_heavy_damaged",
    ],
    "model_series": ["model", "series"],
}
for _col in data.CAT:
    if _col not in GROUPS_SHAP["damage"]:
        GROUPS_SHAP[_col] = [_col]

LABELS_TR = {
    "vehicle_age": "Yaş (yıl)",
    "gb_mileage": "Kilometre",
    "power_hp_val": "Güç (hp)",
    "engine_cc_val": "Hacim (cc)",
    "engine": "Motor (güç + hacim)",
    "damage": "Hasar (13 kolon)",
    "model_series": "Araç modeli + seri",
    "model": "Araç modeli adı",
    "series": "Seri adı",
    "segment": "Segment",
    "kb_body_type": "Kasa tipi",
    "kb_transmission": "Vites",
    "kb_fuel": "Yakıt",
    "kb_drivetrain": "Çekiş",
    "brand": "Marka",
    "hood_state": "Kaput durumu",
    "roof_state": "Tavan durumu",
    "trunk_state": "Bagaj durumu",
    "is_heavy_damaged": "Ağır hasar kaydı",
    "door_changed": "Kapı değişen",
    "door_painted": "Kapı boyalı",
    "door_local": "Kapı lokal",
    "fender_changed": "Çamurluk değişen",
    "fender_painted": "Çamurluk boyalı",
    "fender_local": "Çamurluk lokal",
    "bumper_changed": "Tampon değişen",
    "bumper_painted": "Tampon boyalı",
    "bumper_local": "Tampon lokal",
}
LABELS_EN = {
    "vehicle_age": "Age (years)",
    "gb_mileage": "Mileage",
    "power_hp_val": "Power (hp)",
    "engine_cc_val": "Engine size (cc)",
    "engine": "Engine (hp + cc)",
    "damage": "Damage (13 columns)",
    "model_series": "Model + series name",
    "model": "Car model name",
    "series": "Series name",
    "segment": "Segment",
    "kb_body_type": "Body type",
    "kb_transmission": "Transmission",
    "kb_fuel": "Fuel",
    "kb_drivetrain": "Drivetrain",
    "brand": "Brand",
    "hood_state": "Hood state",
    "roof_state": "Roof state",
    "trunk_state": "Trunk state",
    "is_heavy_damaged": "Heavy damage record",
    "door_changed": "Doors replaced",
    "door_painted": "Doors painted",
    "door_local": "Doors local paint",
    "fender_changed": "Fenders replaced",
    "fender_painted": "Fenders painted",
    "fender_local": "Fenders local paint",
    "bumper_changed": "Bumpers replaced",
    "bumper_painted": "Bumpers painted",
    "bumper_local": "Bumpers local paint",
}

STATE_LABELS = {
    "tr": {"original": "orijinal", "local": "lokal boyalı", "painted": "boyalı", "changed": "değişmiş", "missing": "boş"},
    "en": {"original": "original", "local": "local paint", "painted": "painted", "changed": "replaced", "missing": "missing"},
}


def load_baselines():
    """Returns (baselines dict, sha256 digests dict) for the 5 notebook baseline JSONs."""
    baselines = {}
    digests = {}
    for path in sorted(BASELINES_DIR.glob("*.json")):
        raw = path.read_bytes()
        digests[path.stem] = hashlib.sha256(raw).hexdigest()
        baselines[path.stem] = json.loads(raw.decode("utf-8"))["headline"]
    return baselines, digests


def compute_overview_and_cleaning(all_rows, raw_listings, listings):
    """Computes overview metrics and NB1 cleaning diagnostics (dedup, plates, engine rule, panels, columns)."""
    snaps = sorted(str(s) for s in all_rows["snap"].unique())
    per_ad = all_rows.sort_values(["ad_id", "search_date"]).groupby("ad_id").agg(
        n_snapshots=("search_date", "nunique"),
        n_prices=("price", "nunique"),
        first_price=("price", "first"),
        last_price=("price", "last"),
    )
    seen_again = per_ad["n_snapshots"] > 1
    price_changed = seen_again & (per_ad["n_prices"] > 1)
    price_cut = seen_again & (per_ad["last_price"] < per_ad["first_price"])
    price_rise = seen_again & (per_ad["last_price"] > per_ad["first_price"])

    plate_rows = data.query("SELECT ad_id, gb_plate_origin FROM car_listings WHERE price > 0")
    plate_rows["kind"] = cleaning.plate_kind(plate_rows["gb_plate_origin"])
    plate_rows["is_tr"] = plate_rows["kind"] == "tr"
    ad_plates = plate_rows.groupby("ad_id")["is_tr"].agg(has_tr="any")
    plate_dropped = int((~ad_plates["has_tr"]).sum())

    config = json.loads(data.COLLECTION_CONFIG.read_text(encoding="utf-8"))
    listing_query = config["listing_query"]
    brand_ranges = [config["brands"].get(b, config["brands"]["DEFAULT"]) for b in config["selected_brands"]]
    price_max = max(r["max"] for r in brand_ranges)
    price = listings["price"]

    # Engine bounds rule
    measures = ["engine_cc", "power_hp"]
    bounds = pd.concat([
        pd.DataFrame({
            "measure": m,
            "model": listings["model"],
            "low": listings[f"{m}_low"],
            "up": listings[f"{m}_up"],
            "is_range": listings[f"{m}_is_range"].fillna(False).astype(bool),
        })
        for m in measures
    ], ignore_index=True)
    bounds["is_exact"] = ~bounds["is_range"] & bounds["up"].notna()
    exact_ref = bounds[bounds["is_exact"]].groupby(["measure", "model"])["up"].median().rename("reference").reset_index()
    ranged = bounds[bounds["is_range"] & bounds["low"].notna() & bounds["up"].notna()].merge(
        exact_ref, on=["measure", "model"], how="left"
    )
    ranged = ranged[ranged["reference"].notna()].copy()
    ranged["lower"] = (ranged["low"] - ranged["reference"]).abs()
    ranged["mid"] = ((ranged["low"] + ranged["up"]) / 2 - ranged["reference"]).abs()
    ranged["upper"] = (ranged["up"] - ranged["reference"]).abs()
    ranged["inside"] = (ranged["reference"] >= ranged["low"]) & (ranged["reference"] <= ranged["up"])
    split_counts = bounds.groupby("measure")["is_range"].sum()
    gaps = ranged.groupby("measure")[["lower", "mid", "upper"]].median().round(4)
    inside_pct = (100 * ranged.groupby("measure")["inside"].mean()).round(4)
    engine_percentiles = {
        m: {
            cand: [round(float(v), 1) for v in np.percentile(ranged.loc[ranged["measure"] == m, cand], [5, 25, 50, 75, 95])]
            for cand in ("lower", "mid", "upper")
        }
        for m in measures
    }

    # Unspecified panels
    damage_maps = json.loads(data.DAMAGE_MAPPINGS.read_text(encoding="utf-8"))
    panel_map, status_map = damage_maps["panels"], damage_maps["statuses"]
    unspecified_code = status_map["Belirtilmemiş"]
    answers = {}
    for col in panel_map.values():
        prefix = cleaning.flag_prefix(col)
        flags = [f"{prefix}_{s}" for s in cleaning.FLAG_OF_ANSWER.values()]
        changed = raw_listings[f"{prefix}_degisen"].fillna(0) == 1
        painted = raw_listings[f"{prefix}_boyali"].fillna(0) == 1
        local = raw_listings[f"{prefix}_lokal"].fillna(0) == 1
        all_empty = raw_listings[flags].isna().all(axis=1)
        answers[col] = np.select(
            [changed, painted, local, all_empty],
            [status_map["Değişmiş"], status_map["Boyalı"], status_map["Lokal boyalı"], unspecified_code],
            default=status_map["Orjinal"],
        )
    ans_df = pd.DataFrame(answers, index=raw_listings.index)
    n_panel_answers = int(ans_df.notna().sum().sum())
    n_unspecified = int((ans_df == unspecified_code).sum().sum())
    unspec_per_listing = (ans_df == unspecified_code).sum(axis=1)

    fill_rules = json.loads(data.FILL_RULES.read_text(encoding="utf-8"))
    coded = [c for rule in fill_rules["fill"] for c in rule["columns"]]
    heavy_unspec_pct = float(round(100 * raw_listings["is_heavy_damaged"].isna().mean(), 4))

    # Raw column accounting
    missing_pct = 100 * raw_listings.drop(columns=coded).isna().mean()
    blocks = missing.comissing_blocks(raw_listings, list(missing_pct[missing_pct > 20].index), 0.02)
    block_of = {c: i for i, blk in enumerate(blocks) for c in blk}
    feature_sources = {
        "vehicle_age": ["gb_year", "search_date"],
        "power_hp_val": ["power_hp_low", "power_hp_up"],
        "engine_cc_val": ["engine_cc_up"],
        "segment": ["series", "model"],
    }
    flag_cols = [c for c in raw_listings.columns if c.endswith(("_degisen", "_boyali", "_lokal"))]
    used = set()
    for feat in data.FEATURES:
        used.update(flag_cols if feat.startswith(("roof_state", "hood_state", "trunk_state", "door_", "fender_", "bumper_")) else feature_sources.get(feat, [feat]))
    twins = missing.twin_table(raw_listings, used, {"gb_body_type": "kb daha genel"})
    identity = ["ad_id", "url", "listing_date", "ad_title", "location", "scraped_at", "description_text", "eids_model"]
    derived = [
        "engine_cc_low", "engine_cc_val", "engine_cc_is_range", "power_hp_val", "power_hp_is_range",
        "count_changed", "count_painted", "count_local_painted", "kb_paint_change_summary",
    ]
    raw_cols = [c for c in raw_listings.columns if c != "id"]
    props = pd.DataFrame(index=raw_cols)
    props["missing_pct"] = 100 * raw_listings[raw_cols].isna().mean()
    props["top_value_pct"] = [round(100 * raw_listings[c].value_counts(dropna=False, normalize=True).iloc[0], 1) for c in raw_cols]
    conds = [
        props.index.isin(used),
        props.index == "price",
        props.index.isin(identity),
        props.index.isin(derived),
        props.index.isin(twins["dropped"]),
        props["top_value_pct"] >= 99.0,
        props["missing_pct"] > 40,
        props.index.isin(list(block_of)),
    ]
    labels = ["model", "target", "identity", "derived", "twin", "quasi_constant", "mostly_missing", "block"]
    props["cls"] = np.select(conds, labels, default="not_added")
    n_in_model = int((props["cls"] == "model").sum())
    n_dropped = len(raw_cols) - n_in_model - int((props["cls"] == "target").sum())
    n_not_added = int((props["cls"] == "not_added").sum())

    # Privacy guard: never leak literal ad_id / description_text tokens into site_data.json or reports/*.md.
    privacy_blocked = {"ad_id", "description_text"}
    group_defs = [
        ("A", "quasi_constant"),
        ("B", "twin"),
        ("C", "identity"),
        ("D", "mostly_missing"),
        ("E", "block"),
        ("F", "derived"),
        ("G", "not_added"),
    ]
    dropped_groups = []
    for code, cls_key in group_defs:
        cols_cls = [str(c) for c in props.index[props["cls"] == cls_key]]
        safe_examples = [c for c in cols_cls if c not in privacy_blocked][:6]
        dropped_groups.append({
            "code": code,
            "key": cls_key,
            "count": len(cols_cls),
            "examples": safe_examples,
        })

    twin_highlight = {
        "gb_col": "gb_drivetrain",
        "gb_missing_pct": round(float(100 * raw_listings["gb_drivetrain"].isna().mean()), 4),
        "kb_col": "kb_drivetrain",
        "kb_missing_pct": round(float(100 * raw_listings["kb_drivetrain"].isna().mean()), 4),
    }

    overview = {
        "n_raw": int(len(all_rows)),
        "n_listings": int(len(listings)),
        "n_snapshots": int(len(snaps)),
        "snapshots": snaps,
        "date_start": snaps[0],
        "date_end": snaps[-1],
        "n_features": int(len(data.FEATURES)),
        "raw_columns": int(len(raw_cols)),
        "raw_columns_in_model": n_in_model,
        "raw_columns_dropped": int(n_dropped),
        "raw_columns_not_added": n_not_added,
        "brands": {
            "bmw": int((listings["brand"] == "bmw").sum()),
            "audi": int((listings["brand"] == "audi").sum()),
        },
        "price": {
            "median": int(price.median()),
            "mean": int(round(price.mean())),
            "p10": int(price.quantile(0.1)),
            "p25": int(price.quantile(0.25)),
            "p75": int(price.quantile(0.75)),
            "p90": int(price.quantile(0.9)),
            "skew_raw": round(float(stats.skew(price)), 6),
            "skew_log": round(float(stats.skew(np.log1p(price))), 6),
            "cap": int(price_max),
        },
        "dedup": {
            "seen_again": int(seen_again.sum()),
            "price_changed": int(price_changed.sum()),
            "price_cuts": int(price_cut.sum()),
            "price_rises": int(price_rise.sum()),
            "plate_dropped": plate_dropped,
            "price_at_cap": int((price == price_max).sum()),
            "max_age": int(listings["search_date"].max().year - listing_query["min_year"]),
        },
    }
    cleaning_sec = {
        "engine_rule": {
            "cc_ranged_n": int(split_counts.loc["engine_cc"]),
            "hp_ranged_n": int(split_counts.loc["power_hp"]),
            "cc_ref_ranged_n": int((ranged["measure"] == "engine_cc").sum()),
            "hp_ref_ranged_n": int((ranged["measure"] == "power_hp").sum()),
            "cc_gap_lower": float(gaps.loc["engine_cc", "lower"]),
            "cc_gap_mid": float(gaps.loc["engine_cc", "mid"]),
            "cc_gap_upper": float(gaps.loc["engine_cc", "upper"]),
            "hp_gap_lower": float(gaps.loc["power_hp", "lower"]),
            "hp_gap_mid": float(gaps.loc["power_hp", "mid"]),
            "hp_gap_upper": float(gaps.loc["power_hp", "upper"]),
            "cc_inside_pct": float(inside_pct.loc["engine_cc"]),
            "hp_inside_pct": float(inside_pct.loc["power_hp"]),
            "percentiles": engine_percentiles,
        },
        "damage_unspecified": {
            "panel_pct": round(100 * n_unspecified / n_panel_answers, 4),
            "at_least_one_n": int((unspec_per_listing > 0).sum()),
            "all_unspecified_n": int((unspec_per_listing == len(panel_map)).sum()),
            "heavy_damage_pct": heavy_unspec_pct,
        },
        "columns_kept": {
            "numeric": len(data.NUM),
            "categorical": len(data.CAT),
            "text": len(data.TEXT),
            "numeric_cols": list(data.NUM),
            "categorical_cols": list(data.CAT),
            "text_cols": list(data.TEXT),
        },
        "dropped_groups": dropped_groups,
        "twin_highlight": twin_highlight,
    }
    return overview, cleaning_sec, {"ranged": ranged}


def compute_drivers(listings):
    """Computes market structure, associations, and hedonic regressions (NB2)."""
    seg_path = pd.Series([data.resolve_segment(s, m)[1] for s, m in zip(listings["series"], listings["model"])], index=listings.index)
    raw_seg = cleaning.raw_segment(listings["gb_segment"])
    known_seg = raw_seg.notna()

    by_seg = listings.groupby("segment")["price"].agg(median="median", n="size").sort_values("median")
    by_body = listings.groupby("kb_body_type")["price"].agg(median="median", n="size")
    by_body = by_body[by_body["n"] >= 80].sort_values("median")
    by_age = listings[listings["vehicle_age"] <= 25].groupby("vehicle_age")["price"].agg(median="median", mean="mean", n="size")
    by_age = by_age[by_age["n"] >= 10]
    by_brand = listings.groupby("brand")["price"].agg(n="size", median="median", mean="mean").reindex(["bmw", "audi"])
    cliffs = round(float(market.cliffs_delta(listings.loc[listings["brand"] == "bmw", "price"], listings.loc[listings["brand"] == "audi", "price"])), 3)

    spearman = listings[data.NUM].corr(method="spearman")
    core_cols = ["price", "vehicle_age", "gb_mileage", "power_hp_val", "engine_cc_val", "count_painted", "count_changed", "is_heavy_damaged"]
    sp_core = listings[core_cols].corr(method="spearman")
    ss_df = listings.groupby(["series", "segment"])["price"].agg(median="median", n="size").reset_index().sort_values(["series", "segment"])
    high_pairs = [
        {"a": a, "b": b, "rho": round(float(spearman.loc[a, b]), 3)}
        for a, b in itertools.combinations(data.NUM, 2)
        if abs(spearman.loc[a, b]) > 0.5
    ]
    high_pairs.sort(key=lambda r: abs(r["rho"]), reverse=True)

    # Hedonic regression table (same setup as NB2 §5)
    reg = listings.copy()
    reg["log_price"] = np.log1p(reg["price"])
    reg["age"] = reg["vehicle_age"]
    reg["km100k"] = reg["gb_mileage"] / 1e5
    reg["heavy_damage"] = reg["is_heavy_damaged"]
    reg["painted"] = reg["count_painted"]
    reg["changed"] = reg["count_changed"]
    reg["hp100"] = reg["power_hp_val"] / 100
    reg["litre"] = reg["engine_cc_val"] / 1000
    reg = reg[listings["power_hp_val"].notna() & listings["engine_cc_val"].notna()].copy()
    age_center = float(reg["age"].median())
    km_center = float(reg["km100k"].median())
    reg["age"] = reg["age"] - age_center
    reg["km100k"] = reg["km100k"] - km_center

    condition = "age + I(age ** 2) + km100k + I(km100k ** 2) + age:km100k + heavy_damage + painted + changed"
    engine = "hp100 + litre"
    controls = "C(segment) + C(brand) + C(kb_fuel) + C(kb_transmission)"
    terms_formula = f"{condition} + {engine}"
    term_names = ["age", "I(age ** 2)", "km100k", "I(km100k ** 2)", "age:km100k", "heavy_damage", "painted", "changed", "hp100", "litre"]

    ladder_specs = {
        "identity_segment": (controls, None),
        "identity_model": ("1", "model"),
        "identity_full": (f"{engine} + {controls}", "model"),
        "condition": (condition, None),
        "condition_engine": (terms_formula, None),
        "segment_control": (f"{terms_formula} + {controls}", None),
        "model_control": (f"{terms_formula} + {controls}", "model"),
    }
    y = reg["log_price"].to_numpy()
    total_ss = float(((y - y.mean()) ** 2).sum())
    cv_folds = folds.make_folds(len(reg))
    ladder = {}
    for name, (rhs, gcol) in ladder_specs.items():
        x_df = patsy.dmatrix(rhs, reg, return_type="dataframe")
        x_arr = x_df.to_numpy()
        if gcol is None:
            in_sample = x_arr @ np.linalg.lstsq(x_arr, y, rcond=None)[0]
            oof_pred = hedonic.oof_predictions(x_arr, y, cv_folds)
            n_cols = int(x_arr.shape[1])
        else:
            grp = reg[gcol].to_numpy()
            x_d = (x_df - x_df.groupby(grp).transform("mean")).to_numpy()
            y_d = y - pd.Series(y).groupby(grp).transform("mean").to_numpy()
            beta_w = np.linalg.lstsq(x_d, y_d, rcond=None)[0]
            fe = pd.Series(y - x_arr @ beta_w).groupby(grp).mean()
            in_sample = x_arr @ beta_w + pd.Series(grp).map(fe).to_numpy()
            oof_pred = hedonic.oof_predictions(x_arr, y, cv_folds, group=grp)
            n_cols = int(x_arr.shape[1] + reg[gcol].nunique() - 1)
        ladder[name] = {
            "n_columns": n_cols,
            "r2_in_sample": round(float(1 - ((y - in_sample) ** 2).sum() / total_ss), 6),
            "r2_out_of_fold": round(float(1 - ((y - oof_pred) ** 2).sum() / total_ss), 6),
        }

    parts = {
        "condition_only": round(ladder["model_control"]["r2_out_of_fold"] - ladder["identity_full"]["r2_out_of_fold"], 6),
        "identity_only": round(ladder["model_control"]["r2_out_of_fold"] - ladder["condition"]["r2_out_of_fold"], 6),
    }
    parts["shared"] = round(ladder["model_control"]["r2_out_of_fold"] - parts["condition_only"] - parts["identity_only"], 6)

    cols_cfg = {
        "no_identity": (f"log_price ~ {terms_formula}", None),
        "segment_control": (f"log_price ~ {terms_formula} + {controls}", None),
        "model_control": (f"log_price ~ {terms_formula} + {controls}", "model"),
    }
    fits = {name: hedonic.fit_clustered(reg, fml, cluster="model", absorb=abs_col, tracked=term_names)[0] for name, (fml, abs_col) in cols_cfg.items()}
    coefs = {name: hedonic.coefficient_table(fit, term_names) for name, fit in fits.items()}
    terms_out = {}
    for term in term_names:
        terms_out[term] = {
            col_name: {
                "pct": round(float(tbl.loc[term, "pct"]), 6),
                "lo": round(float(tbl.loc[term, "pct_lo"]), 6),
                "hi": round(float(tbl.loc[term, "pct_hi"]), 6),
            }
            for col_name, tbl in coefs.items()
        }

    age_steps_cfg = [(1, 5), (5, 10), (10, 15), (15, 20)]
    step_formula = f"log_price ~ C(age_years) + bs(km_raw, df=6) + heavy_damage + painted + changed + {engine} + {controls}"
    steps_df = reg.assign(age_years=reg["vehicle_age"], km_raw=reg["gb_mileage"] / 1e5)
    fit_steps, _ = hedonic.fit_clustered(steps_df, step_formula, cluster="model", absorb="model", tracked=[f"C(age_years)[T.{a}]" for p in age_steps_cfg for a in p])
    step_names = list(fit_steps.params.index)
    age_steps = []
    for start, end in age_steps_cfg:
        w = np.zeros(len(step_names))
        w[step_names.index(f"C(age_years)[T.{end}]")] = 1 / (end - start)
        w[step_names.index(f"C(age_years)[T.{start}]")] = -1 / (end - start)
        t = fit_steps.t_test(w)
        lo, hi = t.conf_int(hedonic.ALPHA)[0]
        age_steps.append({
            "from": start,
            "to": end,
            "n": int(reg["vehicle_age"].between(start, end).sum()),
            "pct": round(float(hedonic.pct_effect(t.effect[0])), 6),
            "lo": round(float(hedonic.pct_effect(lo)), 6),
            "hi": round(float(hedonic.pct_effect(hi)), 6),
        })

    panel_counts = {}
    for col in ["painted", "changed"]:
        fml = f"log_price ~ C(bucket) + {terms_formula.replace(f' + {col}', '')} + {controls}"
        lvls = [f"C(bucket)[T.{k}]" for k in range(1, 6)]
        bkt = reg.assign(bucket=reg[col].clip(upper=5))
        fit_c, _ = hedonic.fit_clustered(bkt, fml, cluster="model", absorb="model", tracked=lvls)
        tbl = hedonic.coefficient_table(fit_c, lvls)[["pct", "pct_lo", "pct_hi"]].set_axis([1, 2, 3, 4, 5])
        vc = bkt["bucket"].value_counts()
        panel_counts[col] = [
            {"count": k, "label": "5+" if k == 5 else str(k), "n": int(vc.loc[k]), "pct": round(float(tbl.loc[k, "pct"]), 6),
             "lo": round(float(tbl.loc[k, "pct_lo"]), 6), "hi": round(float(tbl.loc[k, "pct_hi"]), 6)}
            for k in range(1, 6)
        ]

    return {
        "segment_ladder": [{"segment": idx, "median": int(round(r["median"])), "n": int(r["n"])} for idx, r in by_seg.iterrows()],
        "body_median": [{"body": idx, "median": int(round(r["median"])), "n": int(r["n"])} for idx, r in by_body.iterrows() if idx != "missing"],
        "age_price": [{"age": int(a), "median": int(round(r["median"])), "mean": int(round(r["mean"])), "n": int(r["n"])} for a, r in by_age.iterrows()],
        "brand_compare": {
            "bmw": {"n": int(by_brand.loc["bmw", "n"]), "median": int(round(by_brand.loc["bmw", "median"]))},
            "audi": {"n": int(by_brand.loc["audi", "n"]), "median": int(round(by_brand.loc["audi", "median"]))},
            "cliffs_delta": cliffs,
        },
        "association": {
            "theils_series_given_model": round(float(association.theils_u(listings["series"], listings["model"])), 6),
            "theils_model_given_series": round(float(association.theils_u(listings["model"], listings["series"])), 6),
            "spearman_age_mileage": round(float(spearman.loc["vehicle_age", "gb_mileage"]), 6),
            "high_spearman_pairs": high_pairs,
            "segment_from_model_name": int((seg_path != "series_map").sum()),
            "raw_g_segment_listings": int((raw_seg == "G").sum()),
            "raw_segment_differs": int((known_seg & (raw_seg != listings["segment"])).sum()),
        },
        "spearman_core": {
            "keys": core_cols,
            "matrix": [[round(float(sp_core.loc[r, c]), 2) for c in core_cols] for r in core_cols],
        },
        "series_segment": [
            {"series": str(r["series"]), "segment": str(r["segment"]), "median": int(round(r["median"])), "n": int(r["n"])}
            for _, r in ss_df.iterrows()
        ],
        "hedonic": {
            "n": int(len(reg)),
            "clusters": int(reg["model"].nunique()),
            "center": {"age": int(round(age_center)), "km": int(round(km_center * 1e5))},
            "ladder": ladder,
            "variance_parts": parts,
            "terms": terms_out,
            "age_steps": age_steps,
            "panel_counts": panel_counts,
        },
    }


def _round_metrics(m):
    return {"mae": int(round(m["mae"])), "medae": int(round(m["medae"])), "rmse": int(round(m["rmse"])), "mape": round(float(m["mape"]), 6), "r2": round(float(m["r2"]), 6)}


def compute_model_section(listings, model_table, cv_folds, oof):
    """Computes model comparison, comparable-median baselines, brand ablation, LOFO, and final model specs (NB3)."""
    price = listings["price"].to_numpy(dtype=float)
    base = cache.load_or_run(model.oof_lightgbm, model_table, cv_folds)
    base_price = np.expm1(base["pred_log"])
    base_metrics = model.price_metrics(price, base_price)

    series_pred, _ = model.median_baseline(listings["series"], listings["gb_year"], price, cv_folds)
    dealer_pred, dealer_rung = model.median_baseline(listings["model"], listings["gb_year"], price, cv_folds)
    cb_svd = cache.load_or_run(model.oof_catboost, model_table, cv_folds)
    cb_native = cache.load_or_run(model.oof_catboost_native, model_table, cv_folds)

    comparison = {
        "lightgbm": _round_metrics(base_metrics),
        "catboost_svd": _round_metrics(model.price_metrics(price, np.expm1(cb_svd))),
        "catboost_native": _round_metrics(model.price_metrics(price, np.expm1(cb_native))),
        "baseline_model_year": _round_metrics(model.price_metrics(price, dealer_pred)),
        "baseline_series_year": _round_metrics(model.price_metrics(price, series_pred)),
    }

    tiers = {}
    for rung in ("key_year", "key", "overall"):
        mask = dealer_rung == rung
        m = model.price_metrics(price[mask], dealer_pred[mask])
        tiers[rung] = {
            "n": int(mask.sum()),
            "share_pct": round(100 * float(mask.mean()), 6),
            "mae": int(round(m["mae"])),
            "mape": round(float(m["mape"]), 6),
            "r2": round(float(m["r2"]), 6),
        }

    own_cell = dealer_rung == "key_year"
    same_base_mae = float(np.abs(price - dealer_pred)[own_cell].mean())
    same_model_mae = float(np.abs(price - base_price)[own_cell].mean())
    all_gap = comparison["baseline_model_year"]["mae"] - comparison["lightgbm"]["mae"]

    cell_size = listings.groupby(["model", "gb_year"])["price"].transform("size")
    arms = {
        name: cache.load_or_run(model.oof_lightgbm, model_table, cv_folds, drop=drop)
        for name, drop in {"brand_only": ["model", "series", "segment"], "series_model": ["brand"], "brand_series_model": []}.items()
    }
    ablation = {name: _round_metrics(model.price_metrics(price, np.expm1(run["pred_log"]))) for name, run in arms.items()}

    lofo_groups = {"engine": ["power_hp_val", "engine_cc_val"], "damage": GROUPS_SHAP["damage"], "model_series": ["model", "series"]}
    removals = {c: [c] for c in data.NUM}
    for members in lofo_groups.values():
        removals.update({c: [c] for c in members if c not in removals})
    removals.update(lofo_groups)
    lofo_runs = {name: cache.load_or_run(model.oof_lightgbm, model_table, cv_folds, drop=drop) for name, drop in removals.items()}
    flat = ["gb_mileage", "vehicle_age", "damage", "model_series", "engine"]
    lofo_flat = {}
    for name in flat:
        m = model.price_metrics(price, np.expm1(lofo_runs[name]["pred_log"]))
        lofo_flat[name] = {"d_rmse": int(round(m["rmse"] - base_metrics["rmse"])), "d_mape": round(float(m["mape"] - base_metrics["mape"]), 6)}

    final_trees = int(np.median(base["trees"]))
    final = cache.load_or_run(model.fit_final, model_table, final_trees)
    return {
        "cv_trees": [int(t) for t in base["trees"]],
        "final_trees": final_trees,
        "comparison": comparison,
        "baseline_tiers": tiers,
        "comparables": {
            "cells": int(listings.groupby(["model", "gb_year"]).ngroups),
            "no_comparable_pct": round(100 * float((cell_size == 1).mean()), 2),
            "thin_pct": round(100 * float((cell_size < 5).mean()), 2),
            "fallback_pct": round(100 * float((dealer_rung != "key_year").mean()), 2),
        },
        "overall_vs_baseline": {
            "baseline_mae": comparison["baseline_model_year"]["mae"],
            "model_mae": comparison["lightgbm"]["mae"],
            "gap_tl": int(round(all_gap)),
            "improvement_pct": round(100 * all_gap / comparison["baseline_model_year"]["mae"], 4),
            "gap_100_cars_m": round(all_gap * 100 / 1e6, 4),
        },
        "same_listing_vs_baseline": {
            "n": int(own_cell.sum()),
            "share_pct": round(100 * float(own_cell.mean()), 6),
            "baseline_mae": int(round(same_base_mae)),
            "model_mae": int(round(same_model_mae)),
            "gap_tl": int(round(same_base_mae - same_model_mae)),
            "improvement_pct": round(100 * (same_base_mae - same_model_mae) / same_base_mae, 4),
        },
        "brand_ablation": ablation,
        "lofo": lofo_flat,
    }, final, final_trees


def compute_errors_section(listings, model_table, oof):
    """Computes residuals, scale conformal intervals, ±10% hit probability, and single forward test (NB4)."""
    price = listings["price"].to_numpy(dtype=float)
    pred = np.clip(oof["pred_price"].to_numpy(), 0, errors.PRICE_CAP)
    fold = oof["fold"].to_numpy()
    resid = errors.residual_pct(price, pred)
    abs_resid = np.abs(resid)
    log_price = np.log1p(price)
    log_pred = np.log1p(pred)
    log_err = np.abs(log_price - log_pred)

    large = errors.large_error(resid)
    over, under = large & (resid < 0), large & (resid > 0)
    top_idx = errors.top_lira(price, pred, 100)
    sym = errors.symmetric_under_counts(price, pred, 100, n_draws=200, seed=SEED)
    slope, intercept = np.polyfit(pred, price, 1)

    quarters = ["Q1", "Q2", "Q3", "Q4"]
    q_bounds = np.quantile(pred, [0.25, 0.5, 0.75])
    quarter = pd.qcut(pred, 4, labels=quarters).astype(str)
    gap = price - pred
    by_q_df = pd.DataFrame({"quarter": quarter, "abs_resid": abs_resid, "abs_gap": np.abs(gap), "gap": gap}).groupby("quarter").agg(
        n=("gap", "size"),
        median_abs_pct=("abs_resid", "median"),
        lira_sum=("abs_gap", "sum"),
        mae=("abs_gap", "mean"),
    ).reindex(quarters)
    by_q_df["tl_share_pct"] = 100 * by_q_df["lira_sum"] / np.abs(gap).sum()

    cells = listings["model"].astype(str) + "|" + listings["gb_year"].astype(str)
    comparables = interval.other_fold_counts(cells, fold)
    q_single = interval.cross_single_q(log_err, fold)
    q_all = float(np.quantile(log_err, interval.LEVEL))
    scale = cache.load_or_run(interval.cross_scale, model_table, log_err, log_pred, comparables, fold)
    r_scale = scale["r"]
    k_all = interval.conformal_quantile(scale["scores"])
    no_comp = comparables == 0

    arms = {name: interval.arm_summary(price, pred, r, no_comp) for name, r in {"single": q_single, "scale": r_scale}.items()}
    cov = {"single": interval.inside(price, pred, q_single), "scale": interval.inside(price, pred, r_scale)}
    cov_q = {
        q: {
            "n": int((quarter == q).sum()),
            "single_pct": round(100 * float(cov["single"][quarter == q].mean()), 6),
            "scale_pct": round(100 * float(cov["scale"][quarter == q].mean()), 6),
        }
        for q in quarters
    }
    comp_edges = [0, 1, 4, 19, 99, np.inf]
    cell_size = listings.groupby(["model", "gb_year"])["price"].transform("size").to_numpy()
    cell_labels = ["1", "2–4", "5–19", "20–99", "100+"]
    cell_bin = pd.cut(cell_size, comp_edges, labels=cell_labels).astype(str)
    comp_buckets = [
        {
            "bucket": lbl,
            "n": int((cell_bin == lbl).sum()),
            "large_pct": round(100 * float(large[cell_bin == lbl].mean()), 6),
            "over_pct": round(100 * float(over[cell_bin == lbl].mean()), 6),
            "under_pct": round(100 * float(under[cell_bin == lbl].mean()), 6),
        }
        for lbl in cell_labels
    ]

    error_bands = {
        "le_5": {"n": int((abs_resid <= 5).sum()), "pct": round(float(100 * (abs_resid <= 5).mean()), 6)},
        "5_10": {"n": int(((abs_resid > 5) & (abs_resid <= 10)).sum()), "pct": round(float(100 * ((abs_resid > 5) & (abs_resid <= 10)).mean()), 6)},
        "10_20": {"n": int(((abs_resid > 10) & (abs_resid <= 20)).sum()), "pct": round(float(100 * ((abs_resid > 10) & (abs_resid <= 20)).mean()), 6)},
        "gt_20": {"n": int((abs_resid > 20).sum()), "pct": round(float(100 * (abs_resid > 20).mean()), 6)},
    }
    h_lo, h_hi, h_step = -35.0, 35.0, 2.5
    h_edges = np.arange(h_lo, h_hi + h_step * 0.5, h_step)
    h_counts, _ = np.histogram(resid, bins=h_edges)
    residual_hist = {
        "lo": h_lo,
        "hi": h_hi,
        "step": h_step,
        "counts": [int(c) for c in h_counts],
        "below": int((resid < h_lo).sum()),
        "above": int((resid > h_hi).sum()),
    }

    cap_m, nbins = 6.5, 28
    g_edges = np.linspace(0.0, cap_m, nbins + 1)
    h2, _, _ = np.histogram2d(price / 1e6, pred / 1e6, bins=[g_edges, g_edges])
    g_centers = (g_edges[:-1] + g_edges[1:]) / 2
    grid_cells = [
        [round(float(g_centers[i]), 3), round(float(g_centers[j]), 3), int(h2[i, j])]
        for i in range(nbins)
        for j in range(nbins)
        if h2[i, j] > 0
    ]
    out_idx = np.argsort(-np.abs(gap), kind="stable")[:40]
    grid_outliers = [[round(float(price[k] / 1e6), 3), round(float(pred[k] / 1e6), 3)] for k in out_idx]
    pred_vs_true_grid = {"cap_m": cap_m, "nbins": nbins, "cells": grid_cells, "outliers": grid_outliers}

    pm = pd.DataFrame({"model": listings["model"].astype(str), "abs_err": abs_resid}).groupby("model")["abs_err"].agg(n="size", med="median")
    pm["bin"] = pd.cut(pm["n"], comp_edges, labels=cell_labels).astype(str)
    pm_sorted = pm.sort_values(["n", "med"], kind="stable")
    n_vs_err_buckets = [
        {
            "bucket": lbl,
            "x": round(float(pm.loc[pm["bin"] == lbl, "n"].median()), 1),
            "y": round(float(pm.loc[pm["bin"] == lbl, "med"].median()), 6),
            "models": int((pm["bin"] == lbl).sum()),
        }
        for lbl in cell_labels
    ]
    n_vs_error = {
        "cap": 40,
        "points": [[int(r["n"]), round(float(r["med"]), 2)] for _, r in pm_sorted.iterrows()],
        "buckets": n_vs_err_buckets,
    }

    pick = [int(k) for k in np.argsort(-np.abs(gap), kind="stable")[:3]]
    for k in np.argsort(-abs_resid, kind="stable"):
        if int(k) not in pick:
            pick.append(int(k))
        if len(pick) == 5:
            break
    extreme_examples = [
        {
            "brand": str(listings["brand"].iloc[k]).upper(),
            "model": str(listings["model"].iloc[k]),
            "year": int(listings["gb_year"].iloc[k]),
            "km": int(round(listings["gb_mileage"].iloc[k])),
            "actual": int(round(price[k])),
            "pred": int(round(pred[k])),
            "resid_pct": round(float(resid[k]), 1),
            "comparables": int(comparables[k]),
        }
        for k in pick
    ]

    # Axis deviation summary (same logic as NB4 §3.4)
    series_n = listings["series"].map(listings["series"].value_counts())
    fifths = lambda s: pd.qcut(s.fillna(-1).rank(method="first"), 5, labels=False).astype(str)
    labelled = lambda s: s.astype("string").fillna("missing").astype(str)
    input_axes = {
        "age": pd.cut(listings["vehicle_age"], [-1, 3, 7, 12, 18, 25, 99], labels=["0–3", "4–7", "8–12", "13–18", "19–25", "26+"]).astype(str),
        "mileage": fifths(listings["gb_mileage"]),
        "power": fifths(listings["power_hp_val"]),
        "segment": listings["segment"],
        "fuel": listings["kb_fuel"],
        "transmission": listings["kb_transmission"],
        "body_type": listings["kb_body_type"],
        "heavy_damage": labelled(listings["is_heavy_damaged"]),
        "changed_parts": pd.cut(listings["count_changed"].fillna(0), [-1, 0, 1, 3, 99], labels=["0", "1", "2–3", "4+"]).astype(str),
        "series_listings": pd.cut(series_n, [0, 20, 100, 500, np.inf], labels=["1–20", "21–100", "101–500", "501+"]).astype(str),
    }
    input_cov = {"single": [], "scale": []}
    for groups in input_axes.values():
        arr = np.asarray(groups, dtype=str)
        for val in pd.unique(arr):
            mask = arr == val
            if mask.sum() >= 200:
                for arm in ("single", "scale"):
                    input_cov[arm].append(100 * float(cov[arm][mask].mean()))
    single_off_5 = sum(abs(v - 90.0) >= 5 for v in input_cov["single"])
    scale_off_5 = sum(abs(v - 90.0) >= 5 for v in input_cov["scale"])

    hit = log_err <= np.log1p(interval.WITHIN)
    rel = interval.reliability(scale["p"], hit)

    # Single forward test (NB4 §6)
    rows_all = data.add_features(data.load_rows(latest_only=False))
    train, test, train_until, test_snap = forward.split(rows_all)
    cell_of = lambda fr: fr["model"].astype(str) + "|" + fr["gb_year"].astype(str)
    ahead = cache.load_or_run(forward.forward_run, train[data.FEATURES + ["price"]], test[data.FEATURES], cell_of(train), cell_of(test))
    test_price = test["price"].to_numpy(dtype=float)
    test_pred = np.clip(np.expm1(ahead["test_pred_log"]), 0, errors.PRICE_CAP)
    train_pred = np.clip(np.expm1(ahead["train_pred_log"]), 0, errors.PRICE_CAP)
    fwd_ape = np.abs(test_price - test_pred) / test_price * 100
    pos = pd.Series(np.arange(len(listings)), index=listings["ad_id"].to_numpy())
    same_idx = pos.loc[test["ad_id"].to_numpy()].to_numpy()
    oof_same_ape = np.abs(price[same_idx] - pred[same_idx]) / price[same_idx] * 100
    draws = forward.cluster_bootstrap(test["model"], [fwd_ape, oof_same_ape], n_boot=1000, seed=SEED)
    diff_draws = draws[:, 0] - draws[:, 1]

    train_log_err = np.abs(np.log1p(train["price"].to_numpy(dtype=float)) - np.log1p(train_pred))
    q_fwd = interval.conformal_quantile(train_log_err)
    k_fwd = interval.conformal_quantile(ahead["scores"])
    r_fwd = {"single": np.full(len(test), q_fwd), "scale": k_fwd * ahead["test_s"]}
    fwd_no_comp = ahead["test_comparables"] == 0
    fwd_arms = {arm: interval.arm_summary(test_price, test_pred, r, fwd_no_comp) for arm, r in r_fwd.items()}
    signed = (np.log1p(test_price) - np.log1p(test_pred)) * 100
    test_p = interval.p_within(np.sort(ahead["scores"]), ahead["test_s"])
    fwd_rel = interval.reliability(test_p, (np.abs(signed) / 100) <= np.log1p(interval.WITHIN))

    age = listings["vehicle_age"].to_numpy()
    age18 = age >= 18
    seg_fs = listings["segment"].isin(["F", "S"]).to_numpy()

    errors_sec = {
        "summary": {
            "r2_price": round(float(model.price_metrics(price, pred)["r2"]), 6),
            "r2_log": round(float(1 - ((log_price - log_pred) ** 2).sum() / ((log_price - log_price.mean()) ** 2).sum()), 6),
            "abs_resid_median_pct": round(float(np.median(abs_resid)), 6),
            "within_10_pct": round(float(100 * (abs_resid <= 10).mean()), 6),
            "calibration_slope": round(float(slope), 6),
            "calibration_intercept": int(round(intercept)),
            "sym_under_n": int((price / pred > 1.2).sum()),
            "sym_over_n": int((pred / price > 1.2).sum()),
        },
        "by_quartile": [
            {
                "quarter": q,
                "n": int(by_q_df.loc[q, "n"]),
                "median_abs_pct": round(float(by_q_df.loc[q, "median_abs_pct"]), 6),
                "mae": int(round(by_q_df.loc[q, "mae"])),
                "tl_share_pct": round(float(by_q_df.loc[q, "tl_share_pct"]), 6),
            }
            for q in quarters
        ],
        "quartile_bounds": [int(round(b)) for b in q_bounds],
        "large_errors": {
            "n": int(large.sum()),
            "pct": round(float(100 * large.mean()), 6),
            "over_n": int(over.sum()),
            "under_n": int(under.sum()),
            "age_18_plus_pct": round(float(100 * large[age18].mean()), 6),
            "segment_f_s_pct": round(float(100 * large[seg_fs].mean()), 6),
            "top100_under_n": int((price[top_idx] > pred[top_idx]).sum()),
            "top100_sym_under_mean": round(float(sym.mean()), 4),
        },
        "comparable_buckets": comp_buckets,
        "bands": error_bands,
        "residual_hist": residual_hist,
        "pred_vs_true_grid": pred_vs_true_grid,
        "n_vs_error": n_vs_error,
        "extreme_examples": extreme_examples,
        "interval": {
            "single": {
                "q_all": round(q_all, 6),
                "lower_pct": round(float(100 * np.expm1(-q_all)), 6),
                "upper_pct": round(float(100 * np.expm1(q_all)), 6),
                "coverage_pct": round(float(arms["single"]["coverage"]), 6),
                "width_median_pct": round(float(arms["single"]["width_median"]), 6),
                "interval_score": round(float(arms["single"]["interval_score"]), 6),
                "no_comparable_pct": round(float(arms["single"]["coverage_no_comparable"]), 6),
                "input_groups_off_5": int(single_off_5),
            },
            "scale": {
                "k": round(float(k_all), 6),
                "coverage_pct": round(float(arms["scale"]["coverage"]), 6),
                "width_median_pct": round(float(arms["scale"]["width_median"]), 6),
                "interval_score": round(float(arms["scale"]["interval_score"]), 6),
                "no_comparable_pct": round(float(arms["scale"]["coverage_no_comparable"]), 6),
                "input_groups_off_5": int(scale_off_5),
                "narrower_than_single_pct": round(float(100 * (r_scale < q_single).mean()), 6),
            },
            "coverage_by_quartile": cov_q,
            "hit_probability": {
                "mean_predicted_pct": round(float(rel["mean_predicted"]), 6),
                "mean_observed_pct": round(float(rel["mean_observed"]), 6),
                "brier": round(float(rel["brier"]), 6),
                "brier_skill_pct": round(float(rel["skill_pct"]), 6),
                "by_shown": [
                    {"shown": int(n), "n": int(row["n"]), "observed_pct": round(float(row["observed"]), 6)}
                    for n, row in rel["by_shown"].iterrows()
                ],
                "deciles": [{"predicted": round(float(r["predicted"]), 6), "observed": round(float(r["observed"]), 6)} for _, r in rel["deciles"].iterrows()],
            },
        },
        "forward_test": {
            "train_until": str(train_until),
            "test_snap": str(test_snap),
            "train_n": int(len(train)),
            "test_n": int(len(test)),
            "trees": int(ahead["trees"]),
            "mape": round(float(fwd_ape.mean()), 6),
            "oof_same_mape": round(float(oof_same_ape.mean()), 6),
            "mape_difference": round(float(fwd_ape.mean() - oof_same_ape.mean()), 6),
            "mape_diff_ci": [round(float(np.percentile(diff_draws, 2.5)), 6), round(float(np.percentile(diff_draws, 97.5)), 6)],
            "single_coverage_pct": round(float(fwd_arms["single"]["coverage"]), 6),
            "scale_coverage_pct": round(float(fwd_arms["scale"]["coverage"]), 6),
            "scale_no_comparable_coverage_pct": round(float(fwd_arms["scale"]["coverage_no_comparable"]), 6),
            "scale_k": round(float(k_fwd), 6),
            "hit_mean_predicted_pct": round(float(fwd_rel["mean_predicted"]), 6),
            "hit_mean_observed_pct": round(float(fwd_rel["mean_observed"]), 6),
            "deciles": [{"predicted": round(float(r["predicted"]), 6), "observed": round(float(r["observed"]), 6)} for _, r in fwd_rel["deciles"].iterrows()],
        },
    }
    err_ctx = {
        "resid": resid,
        "price": price,
        "pred": pred,
        "pm": pm,
    }
    return errors_sec, err_ctx


def compute_shap_section(listings, model_table, cv_folds, oof, final_trees):
    """Computes OOF TreeSHAP group shares, directional checks, variant comparison, and median-error example (NB5)."""
    price = listings["price"].to_numpy(dtype=float)
    explained = cache.load_or_run(shap_tools.oof_shap, model_table, cv_folds, oof["pred_log"].to_numpy())
    values = explained["values"]

    def group_table(tbl, grp=GROUPS_SHAP):
        out = shap_summary.group_importance(tbl, grp)
        sums = shap_summary.group_sums(tbl, grp)
        out["typical"] = 100 * np.abs(np.expm1(sums)).median()
        out["down"] = 100 * (sums < 0).mean()
        return out

    groups = group_table(values)
    joint = group_table(values, {"age_mileage": ["vehicle_age", "gb_mileage"], **{k: v for k, v in GROUPS_SHAP.items() if k not in ("vehicle_age", "gb_mileage")}})

    fine_cfg = {c: [c] for c in data.CAT + data.NUM}
    fine_cfg["model_series"] = ["model", "series"]
    fine = shap_summary.group_importance(values, fine_cfg)

    spearman_dir = {}
    for item in ("vehicle_age", "gb_mileage", "power_hp_val"):
        x = listings[item].to_numpy(dtype=float)
        ok = np.isfinite(x)
        spearman_dir[item] = round(float(spearmanr(x[ok], values[item].to_numpy()[ok]).statistic), 6)

    age = listings["vehicle_age"].to_numpy(dtype=float)
    young, old = (age >= 0) & (age < 3), (age >= 18) & (age < 100)
    age_s = values["vehicle_age"].to_numpy()
    pred_price = oof["pred_price"].to_numpy()
    age_ratio = float(np.exp(np.median(age_s[young]) - np.median(age_s[old])))
    pred_ratio = float(np.median(pred_price[young]) / np.median(pred_price[old]))

    power = listings["power_hp_val"].to_numpy(dtype=float)
    power_s = values["power_hp_val"].to_numpy()
    hp_bands = [(0, 150), (150, 200), (200, 250), (250, np.inf)]
    hp_meds = [float(np.median(power_s[(power >= lo) & (power < hi)])) for lo, hi in hp_bands]
    hp_ratio = float(np.exp(hp_meds[-1] - hp_meds[0]))

    mileage = listings["gb_mileage"].to_numpy(dtype=float)
    _, km_steps = shap_summary.window_steps(mileage, values["gb_mileage"], [(0, 50_000), (100_000, 150_000), (200_000, 250_000), (350_000, np.inf)])
    km_band = (mileage >= 150_000) & (mileage < 250_000)
    km_young = float(np.median(values["gb_mileage"].to_numpy()[km_band & (age < 10)]))
    km_old = float(np.median(values["gb_mileage"].to_numpy()[km_band & (age >= 10)]))

    variants = {
        "lightgbm": cache.load_or_run(shap_tools.final_lightgbm_shap, model_table, final_trees),
        "catboost": cache.load_or_run(shap_tools.final_catboost_shap, model_table),
    }
    var_groups = {name: group_table(run["values"]) for name, run in {"oof": explained, **variants}.items()}
    var_share = pd.DataFrame({name: tbl["share"] for name, tbl in var_groups.items()}).loc[groups.index]
    lgb_v, cb_v = variants["lightgbm"]["values"], variants["catboost"]["values"]

    # Median-error listing example (no ad_id!)
    abs_resid = np.abs(errors.residual_pct(price, pred_price))
    chosen = shap_summary.median_listing(abs_resid)
    ex = listings.iloc[chosen]
    fine_values = shap_summary.group_sums(values, fine_cfg)
    row_values = fine_values.iloc[chosen]
    order = row_values.abs().sort_values(ascending=False, kind="stable").index
    row_base, row_pred = float(explained["base"][chosen]), float(explained["pred_log"][chosen])
    base_price_exact = int(round(float(np.expm1(row_base))))
    top_items = []
    cur_wf = row_base
    for k in order[:5]:
        phi_k = float(row_values[k])
        p0 = float(np.expm1(cur_wf))
        cur_wf += phi_k
        p1 = float(np.expm1(cur_wf))
        top_items.append({
            "key": k,
            "phi": round(phi_k, 6),
            "factor": round(float(np.exp(phi_k)), 6),
            "delta_tl": int(round(p1 - p0)),
            "cum_tl": int(round(p1)),
        })
    rest_keys = order[5:]
    other_phi_raw = float(row_values[rest_keys].sum())
    p_after_5 = float(np.expm1(cur_wf))
    pred_price_exact = int(round(float(np.expm1(row_pred))))

    shap_sec = {
        "n_listings": int(len(values)),
        "additivity_max_gap": float(f"{explained['additivity']:.1e}"),
        "groups": [
            {
                "key": g,
                "mean_abs": round(float(r["value"]), 6),
                "share_pct": round(float(r["share"]), 6),
                "typical_pct": round(float(r["typical"]), 6),
                "down_pct": round(float(r["down"]), 6),
            }
            for g, r in groups.iterrows()
        ],
        "age_mileage_share_pct": round(float(joint.loc["age_mileage", "share"]), 6),
        "age_mileage_typical_pct": round(float(joint.loc["age_mileage", "typical"]), 6),
        "brand_mean_abs": round(float(groups.loc["brand", "value"]), 6),
        "spearman": {
            "age": spearman_dir["vehicle_age"],
            "mileage": spearman_dir["gb_mileage"],
            "power": spearman_dir["power_hp_val"],
        },
        "curves": {
            "age_ends_age_ratio": round(age_ratio, 6),
            "age_ends_pred_ratio": round(pred_ratio, 6),
            "hp_band_ratio": round(hp_ratio, 6),
            "km_first_step_pct": round(float(km_steps["drop_per_100k"].iloc[0]), 6),
            "km_band_young_median": round(km_young, 6),
            "km_band_old_median": round(km_old, 6),
        },
        "model_comparison": {
            "final_oof_max_share_gap": round(float((var_share["lightgbm"] - var_share["oof"]).abs().max()), 6),
            "shares": [
                {
                    "key": g,
                    "oof_pct": round(float(var_share.loc[g, "oof"]), 6),
                    "lightgbm_pct": round(float(var_share.loc[g, "lightgbm"]), 6),
                    "catboost_pct": round(float(var_share.loc[g, "catboost"]), 6),
                }
                for g in groups.index
            ],
            "corr_age": round(float(np.corrcoef(lgb_v["vehicle_age"], cb_v["vehicle_age"])[0, 1]), 6),
            "corr_mileage": round(float(np.corrcoef(lgb_v["gb_mileage"], cb_v["gb_mileage"])[0, 1]), 6),
            "corr_age_mileage": round(float(np.corrcoef(lgb_v["vehicle_age"] + lgb_v["gb_mileage"], cb_v["vehicle_age"] + cb_v["gb_mileage"])[0, 1]), 6),
        },
        "example": {
            "model": str(ex["model"]),
            "series": str(ex["series"]),
            "brand": str(ex["brand"]),
            "year": int(ex["gb_year"]),
            "mileage": int(ex["gb_mileage"]),
            "power_hp": int(ex["power_hp_val"]),
            "actual_price": int(round(price[chosen])),
            "pred_price": pred_price_exact,
            "base_price": base_price_exact,
            "abs_resid_pct": round(float(abs_resid[chosen]), 6),
            "base_log": round(row_base, 6),
            "contribution_sum_log": round(float(row_values.sum()), 6),
            "top_items": top_items,
            "other_count": int(len(rest_keys)),
            "other_phi": round(other_phi_raw, 6),
            "other_factor": round(float(np.exp(other_phi_raw)), 6),
            "other_delta_tl": int(round(pred_price_exact - p_after_5)),
        },
    }
    plot_ctx = {
        "fine": fine,
        "fine_values": fine_values,
        "values": values,
        "chosen": chosen,
        "row_base": row_base,
        "row_values": row_values,
        "example": ex,
        "actual_price": float(price[chosen]),
        "pred_price": float(np.expm1(row_pred)),
        "var_share": var_share,
    }
    return shap_sec, plot_ctx


def assert_baseline_crosscheck(site_data, baselines):
    """Verifies site_data.json matches committed notebook baseline numbers."""
    checks = [
        ("n_listings", site_data["overview"]["n_listings"], baselines["1_data_and_cleaning"]["listings"], None),
        ("lightgbm_mae", site_data["model"]["comparison"]["lightgbm"]["mae"], baselines["3_price_model"]["lightgbm_mae"], None),
        ("lightgbm_mape", site_data["model"]["comparison"]["lightgbm"]["mape"], baselines["3_price_model"]["lightgbm_mape"], 2),
        ("model_year_mae", site_data["model"]["comparison"]["baseline_model_year"]["mae"], baselines["3_price_model"]["model_year_mae"], None),
        ("age_pct", site_data["drivers"]["hedonic"]["terms"]["age"]["model_control"]["pct"], baselines["2_what_drives_price"]["age_pct"], 2),
        ("scale_coverage_pct", site_data["errors"]["interval"]["scale"]["coverage_pct"], baselines["4_errors_and_interval"]["scale_coverage_pct"], 2),
        ("scale_no_comp_pct", site_data["errors"]["interval"]["scale"]["no_comparable_pct"], baselines["4_errors_and_interval"]["scale_no_comparable_coverage_pct"], 2),
        ("forward_mape", site_data["errors"]["forward_test"]["mape"], baselines["4_errors_and_interval"]["forward_mape"], 2),
        ("forward_scale_cov", site_data["errors"]["forward_test"]["scale_coverage_pct"], baselines["4_errors_and_interval"]["forward_scale_coverage_pct"], 2),
        ("spearman_age", site_data["shap"]["spearman"]["age"], baselines["5_shap"]["spearman_age"], 4),
        ("catboost_age_pct", site_data["shap"]["model_comparison"]["shares"][0]["catboost_pct"], baselines["5_shap"]["catboost_share_age_pct"], 1),
    ]
    for name, got, exp, digits in checks:
        cmp_val = round(got, digits) if digits is not None else got
        if cmp_val != exp:
            raise ValueError(f"Baseline mismatch on {name}: got {cmp_val!r} (raw {got!r}), expected {exp!r}")


def _save_fig(fig, path, dpi=150):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def generate_figures(fig_dir, site_data, listings, raw_ctx, err_ctx, shap_ctx):
    """Generates TR and EN figures deterministically in fig_dir."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    for lang in ("tr", "en"):
        tr = lang == "tr"
        lbls = LABELS_TR if tr else LABELS_EN
        states = STATE_LABELS[lang]

        # 01-base-vs-model
        fig, ax = plt.subplots(figsize=(6.2, 3.3))
        all_m = site_data["model"]["overall_vs_baseline"]
        same_m = site_data["model"]["same_listing_vs_baseline"]
        cats = [
            "Bütün ilanlar\n(hepsi)" if tr else "All listings\n(overall)",
            "Emsali olan ilanlar\n(model+yıl hücresi)" if tr else "Listings with comparables\n(same model+year)",
        ]
        x = np.arange(len(cats))
        b_vals = [all_m["baseline_mae"] / 1e3, same_m["baseline_mae"] / 1e3]
        m_vals = [all_m["model_mae"] / 1e3, same_m["model_mae"] / 1e3]
        bars1 = ax.bar(x - 0.19, b_vals, width=0.36, color=NEUTRAL, label="Emsal medyanı (taban)" if tr else "Comparable median (baseline)")
        bars2 = ax.bar(x + 0.19, m_vals, width=0.36, color=ACCENT, label="Tahmin modeli (LightGBM)" if tr else "Prediction model (LightGBM)")
        for bars in (bars1, bars2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 3, f"₺{h:.0f}K", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x, cats)
        ax.set_ylim(0, max(b_vals) * 1.24)
        ax.set_ylabel("Ortalama mutlak hata (bin ₺)" if tr else "Mean absolute error (₺K)")
        ax.set_title("Emsal medyanı vs tahmin modeli — MAE (₺)" if tr else "Comparable median vs model — MAE (₺)", fontsize=10)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        _save_fig(fig, fig_dir / f"{lang}-01-base-vs-model.png")

        # 02-hedonic-effects
        terms_order = [("age", "Yaş (+1 yıl)" if tr else "Age (+1 year)"),
                       ("km100k", "Kilometre (+100 bin)" if tr else "Mileage (+100k km)"),
                       ("heavy_damage", "Ağır hasar kaydı" if tr else "Heavy damage record"),
                       ("changed", "Değişen parça (her biri)" if tr else "Changed panel (each)"),
                       ("painted", "Boyalı parça (her biri)" if tr else "Painted panel (each)")]
        hed_terms = site_data["drivers"]["hedonic"]["terms"]
        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        y_pos = np.arange(len(terms_order))
        for offset, col_key, label, col_color in [(-0.14, "segment_control", "Segment kontrolü" if tr else "Segment control", NEUTRAL),
                                                  (0.14, "model_control", "Araç modeli kontrolü" if tr else "Car model control", ACCENT)]:
            pts = [hed_terms[k][col_key]["pct"] for k, _ in terms_order]
            lo = [hed_terms[k][col_key]["pct"] - hed_terms[k][col_key]["lo"] for k, _ in terms_order]
            hi = [hed_terms[k][col_key]["hi"] - hed_terms[k][col_key]["pct"] for k, _ in terms_order]
            ax.errorbar(pts, y_pos + offset, xerr=[lo, hi], fmt="o", ms=5, capsize=3, lw=1.3, color=col_color, label=label)
        ax.axvline(0, color="#666", ls="--", lw=0.8)
        ax.set_yticks(y_pos, [lbl for _, lbl in terms_order])
        ax.invert_yaxis()
        ax.set_xlabel("Kontrollü fiyat farkı (%)" if tr else "Controlled price difference (%)")
        ax.set_title("Hedonik etkiler (segment ve araç modeli kontrolü, %95 GA)" if tr else "Hedonic differences (segment vs car-model control, 95% CI)", fontsize=10)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")
        _save_fig(fig, fig_dir / f"{lang}-02-hedonic-effects.png")

        # 03-quartile-error
        qs = site_data["errors"]["by_quartile"]
        q_labels = ["Q1 (en ucuz)" if tr else "Q1 (cheapest)", "Q2", "Q3", "Q4 (en pahalı)" if tr else "Q4 (costliest)"]
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4))
        axes[0].bar(q_labels, [r["median_abs_pct"] for r in qs], color=ACCENT)
        axes[0].set_ylabel("Medyan |artık| (%)" if tr else "Median |residual| (%)")
        axes[0].set_title("Yüzde hata (ucuz araçta büyük)" if tr else "Percentage error (higher on cheap cars)", fontsize=10)
        axes[1].bar(q_labels, [r["mae"] / 1e3 for r in qs], color=AMBER)
        axes[1].set_ylabel("Ortalama |₺ hata| (bin ₺)" if tr else "Mean |₺ error| (₺K)")
        axes[1].set_title("₺ hata (pahalı araçta büyük)" if tr else "₺ error (higher on costly cars)", fontsize=10)
        for ax, vals, fmt in [(axes[0], [r["median_abs_pct"] for r in qs], lambda v: f"%{v:.1f}".replace(".", ",") if tr else f"{v:.1f}%"),
                              (axes[1], [r["mae"] / 1e3 for r in qs], lambda v: f"₺{v:.0f}K")]:
            ax.set_ylim(0, max(vals) * 1.18)
            for idx, v in enumerate(vals):
                ax.text(idx, v * 1.02, fmt(v), ha="center", va="bottom", fontsize=8)
        _save_fig(fig, fig_dir / f"{lang}-03-quartile-error.png")

        # 04-interval-coverage
        cov_q = site_data["errors"]["interval"]["coverage_by_quartile"]
        iv = site_data["errors"]["interval"]
        fwd = site_data["errors"]["forward_test"]
        cats = ["Q1", "Q2", "Q3", "Q4", "Emsalsiz\n(OOF)" if tr else "No comp.\n(OOF)", "İleri test\n(yeni)" if tr else "Forward\n(new)"]
        s_cov = [cov_q[q]["single_pct"] for q in ("Q1", "Q2", "Q3", "Q4")] + [iv["single"]["no_comparable_pct"], fwd["single_coverage_pct"]]
        sc_cov = [cov_q[q]["scale_pct"] for q in ("Q1", "Q2", "Q3", "Q4")] + [iv["scale"]["no_comparable_pct"], fwd["scale_coverage_pct"]]
        x = np.arange(len(cats))
        fig, ax = plt.subplots(figsize=(7.4, 3.6))
        ax.bar(x - 0.19, s_cov, width=0.36, color=NEUTRAL, label="Eski tek pay" if tr else "Legacy single margin")
        ax.bar(x + 0.19, sc_cov, width=0.36, color=ACCENT, label="Ölçek modeli" if tr else "Scale model")
        ax.axhline(90, color="black", ls="--", lw=0.9, label="Hedef %90" if tr else "90% target")
        ax.set_xticks(x, cats)
        ax.set_ylim(55, 100)
        ax.set_ylabel("Kapsama (%)" if tr else "Coverage (%)")
        ax.set_title("%90 aralık kapsaması: çeyrekler, emsalsiz ve ileri test" if tr else "90% interval coverage: quartiles, no comparables, forward test", fontsize=10)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")
        _save_fig(fig, fig_dir / f"{lang}-04-interval-coverage.png")

        # 05-engine-rule
        ranged = raw_ctx["ranged"]
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
        cands = ["lower", "mid", "upper"]
        cand_names = ["Alt sınır" if tr else "Lower", "Orta nokta" if tr else "Midpoint", "Üst sınır" if tr else "Upper"]
        chosen_rule = {"engine_cc": "upper", "power_hp": "mid"}
        titles = {"engine_cc": "Motor hacmi (cc)" if tr else "Engine size (cc)", "power_hp": "Motor gücü (hp)" if tr else "Power (hp)"}
        for ax, m in zip(axes, ("engine_cc", "power_hp")):
            part = ranged[ranged["measure"] == m]
            ax.boxplot([part[c] for c in cands], whis=(5, 95), showfliers=False)
            xlabels = [n + (("\n(seçilen)" if tr else "\n(chosen)") if c == chosen_rule[m] else "") for c, n in zip(cands, cand_names)]
            ax.set_xticks([1, 2, 3], xlabels)
            ax.set_title(titles[m], fontsize=10)
            ax.set_ylabel("|aday − referans|" if tr else "|candidate − reference|")
            ax.set_ylim(bottom=0)
        _save_fig(fig, fig_dir / f"{lang}-05-engine-rule.png")

        # 06-hedonic-ladder
        lad = site_data["drivers"]["hedonic"]["ladder"]
        lad_order = [
            ("identity_segment", "Yalnız segment/marka/yakıt/vites" if tr else "Segment/brand/fuel/trans only"),
            ("condition", "Yalnız durum (yaş, km, hasar)" if tr else "Condition only (age, km, damage)"),
            ("identity_model", "Yalnız araç modelinin adı" if tr else "Car model name only"),
            ("identity_full", "Tam kimlik (+ motor + kontroller)" if tr else "Full identity (+ engine + controls)"),
            ("condition_engine", "Durum + motor" if tr else "Condition + engine"),
            ("segment_control", "Durum + motor + segment kontrolü" if tr else "Condition + engine + segment control"),
            ("model_control", "Durum + motor + araç modeli kontrolü" if tr else "Condition + engine + model control"),
        ]
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        y_l = np.arange(len(lad_order))
        vals = [lad[k]["r2_out_of_fold"] for k, _ in lad_order]
        ax.barh(y_l, vals, color=[ACCENT if k == "model_control" else NEUTRAL for k, _ in lad_order])
        for i, v in enumerate(vals):
            lbl_r2 = f"{v:.3f}".replace(".", ",") if tr else f"{v:.3f}"
            ax.text(v + 0.01, i, lbl_r2, va="center", fontsize=8)
        ax.set_yticks(y_l, [lbl for _, lbl in lad_order])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("Kat dışı R² (log fiyat)" if tr else "Out-of-fold R² (log price)")
        ax.set_title("Hedonik R² merdiveni" if tr else "Hedonic out-of-fold R² ladder", fontsize=10)
        _save_fig(fig, fig_dir / f"{lang}-06-hedonic-ladder.png")

        # 07-lofo
        lofo = site_data["model"]["lofo"]
        lofo_keys = list(lofo.keys())
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.0), sharey=True)
        axes[0].barh([lbls[k] for k in lofo_keys], [lofo[k]["d_rmse"] / 1e3 for k in lofo_keys], color=ACCENT)
        axes[1].barh([lbls[k] for k in lofo_keys], [lofo[k]["d_mape"] for k in lofo_keys], color=AMBER)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("ΔRMSE (bin ₺)" if tr else "ΔRMSE (₺K)")
        axes[1].set_xlabel("ΔMAPE (puan)" if tr else "ΔMAPE (pts)")
        fig.suptitle("LOFO: grup çıkarılınca kat dışı hata artışı" if tr else "LOFO: OOF error increase when group is dropped", fontsize=10)
        _save_fig(fig, fig_dir / f"{lang}-07-lofo.png")

        # 08-hit-reliability
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        ax.plot([40, 100], [40, 100], "k--", lw=0.8)
        oof_d = site_data["errors"]["interval"]["hit_probability"]["deciles"]
        fwd_d = fwd["deciles"]
        ax.plot([r["predicted"] for r in oof_d], [r["observed"] for r in oof_d], "o-", color=ACCENT, ms=4.5, label="Kat dışı (OOF)" if tr else "Out-of-fold (OOF)")
        ax.plot([r["predicted"] for r in fwd_d], [r["observed"] for r in fwd_d], "s-", color=AMBER, ms=4.5, label="İleri test" if tr else "Forward test")
        ax.set(xlim=(40, 100), ylim=(40, 100),
               xlabel="Öngörülen ±%10 isabet olasılığı (%)" if tr else "Predicted ±10% hit probability (%)",
               ylabel="Gerçekleşen isabet (%)" if tr else "Observed hit (%)")
        ax.set_title("İsabet olasılığı güvenilirliği" if tr else "Hit probability reliability", fontsize=10)
        ax.legend(frameon=False, fontsize=8.5)
        _save_fig(fig, fig_dir / f"{lang}-08-hit-reliability.png")

        # 09-shap-groups
        grps = site_data["shap"]["groups"]
        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        ax.barh([lbls[r["key"]] for r in grps], [r["share_pct"] for r in grps], color=ACCENT)
        for i, r in enumerate(grps):
            lbl_val = f"%{r['share_pct']:.1f}".replace(".", ",") if tr else f"{r['share_pct']:.1f}%"
            ax.text(r["share_pct"] + 0.5, i, lbl_val, va="center", fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, max(r["share_pct"] for r in grps) * 1.16)
        ax.set_xlabel("Ortalama |SHAP| payı (%)" if tr else "Mean |SHAP| share (%)")
        ax.set_title("OOF SHAP grup payları (LightGBM)" if tr else "OOF SHAP group shares (LightGBM)", fontsize=10)
        _save_fig(fig, fig_dir / f"{lang}-09-shap-groups.png")

        # 10-shap-beeswarm
        top12 = list(shap_ctx["fine"].index[:12])
        colour = pd.DataFrame({item: listings[item].rank(pct=True).to_numpy() if item in data.NUM else np.nan for item in top12})
        fig, ax = plt.subplots(figsize=(7.6, 5.0))
        img = shap_summary.beeswarm(ax, shap_ctx["fine_values"][top12], colour, [lbls[item] for item in top12], seed=SEED)
        cb = fig.colorbar(img, ax=ax, label="Öznitelik değeri (sıra)" if tr else "Feature value (rank)", ticks=[0, 1])
        cb.ax.set_yticklabels(["Düşük" if tr else "Low", "Yüksek" if tr else "High"])
        ax.set_xlabel("Katkı (log); sağ tahmini yukarı iter" if tr else "Contribution (log); right increases price")
        n_fmt_tr = f"{len(listings):,}".replace(",", ".")
        n_fmt_en = f"{len(listings):,}"
        ax.set_title(f"OOF SHAP arı kovanı ({n_fmt_tr} ilanın tamamı)" if tr else f"OOF SHAP beeswarm (all {n_fmt_en} listings)", fontsize=10)
        _save_fig(fig, fig_dir / f"{lang}-10-shap-beeswarm.png")

        # 11-shap-models
        top6 = [r["key"] for r in grps[:6]]
        vs = shap_ctx["var_share"].loc[top6]
        fig, ax = plt.subplots(figsize=(7.6, 3.6))
        pos = np.arange(len(top6))
        ax.bar(pos - 0.19, vs["lightgbm"], width=0.36, color=ACCENT, label="LightGBM (final)")
        ax.bar(pos + 0.19, vs["catboost"], width=0.36, color=BLUE, label="CatBoost (SVD)")
        ax.set_xticks(pos, [lbls[k] for k in top6], rotation=18, ha="right")
        ax.set_ylabel("SHAP payı (%)" if tr else "SHAP share (%)")
        ax.set_title("Aynı doğrulukta iki modelin SHAP pay dağılımı" if tr else "SHAP shares across two equally accurate models", fontsize=10)
        ax.legend(frameon=False, fontsize=8.5)
        _save_fig(fig, fig_dir / f"{lang}-11-shap-models.png")

        # 12-shap-waterfall
        ex = shap_ctx["example"]
        units = {"vehicle_age": "yıl" if tr else "yr", "power_hp_val": "hp", "engine_cc_val": "cc"}
        def _fmt_val(item):
            if item == "model_series":
                return f"{ex['model']} ({ex['series']})"
            v = ex[item]
            if item in data.NUM:
                num_s = f"{v:,.0f}".replace(",", "." if tr else ",") if pd.notna(v) else states["missing"]
                return f"{num_s} km" if item == "gb_mileage" else f"{num_s} {units[item]}" if item in units else num_s
            return states.get(v, str(v))

        rv = shap_ctx["row_values"]
        ord_idx = rv.abs().sort_values(ascending=False, kind="stable").index
        top_keys = list(ord_idx[:5])
        rest_keys = list(ord_idx[5:])
        wf_rows = [(f"{lbls[k]} = {_fmt_val(k)}", float(rv[k])) for k in top_keys]
        if rest_keys:
            other_lbl = f"Diğer ({len(rest_keys)} kalem)" if tr else f"Other ({len(rest_keys)} features)"
            wf_rows.append((other_lbl, float(rv[rest_keys].sum())))

        base_v = float(shap_ctx["row_base"])
        ends = base_v + np.cumsum([0.0] + [val for _, val in wf_rows])
        p_starts = np.expm1(ends[:-1])
        p_ends = np.expm1(ends[1:])
        deltas_tl = p_ends - p_starts
        x_min, x_max = float(ends.min()), float(ends.max())
        span = max(x_max - x_min, 1e-4)

        fig, ax = plt.subplots(figsize=(8.6, 4.3))
        for i, (_, val) in enumerate(wf_rows):
            ax.barh(i, val, left=ends[i], color=ACCENT if val > 0 else "#b91c1c", height=0.56, zorder=3)
            d_tl = float(deltas_tl[i])
            pct = (np.exp(val) - 1.0) * 100.0
            s_tl = "+" if d_tl >= 0 else "−"
            s_pct = "+" if pct >= 0 else "−"
            k_str = f"{round(abs(d_tl) / 1e3):,}".replace(",", "." if tr else ",")
            p_num = f"{abs(pct):.1f}".replace(".", ",") if tr else f"{abs(pct):.1f}"
            p_str = f"{s_pct}%{p_num}" if tr else f"{s_pct}{p_num}%"
            ann = f"{s_tl}₺{k_str}K ({p_str})"
            if val >= 0:
                ax.text(ends[i + 1] + 0.016 * span, i, ann, va="center", ha="left", fontsize=8.2, color="#1a1a1a", zorder=4)
            else:
                ax.text(ends[i + 1] - 0.016 * span, i, ann, va="center", ha="right", fontsize=8.2, color="#1a1a1a",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0), zorder=4)

        base_tl_s = f"₺{round(float(np.expm1(base_v))):,}".replace(",", "." if tr else ",")
        pred_tl_s = f"₺{round(float(shap_ctx['pred_price'])):,}".replace(",", "." if tr else ",")
        act_tl_s = f"₺{round(float(shap_ctx['actual_price'])):,}".replace(",", "." if tr else ",")

        ax.axvline(base_v, color="0.45", ls="--", lw=0.9, zorder=2)
        ax.axvline(ends[-1], color="#1a1a1a", lw=1.0, zorder=2)
        ax.text(base_v + 0.015 * span, -0.64,
                f"{'Taban (ort.)' if tr else 'Base (avg)'}: {base_tl_s}",
                va="center", ha="left", fontsize=8.2, color="0.3", fontweight="normal")
        ax.text(ends[-1] + 0.015 * span, -0.64,
                f"{'Tahmin' if tr else 'Predicted'}: {pred_tl_s}",
                va="center", ha="left", fontsize=8.2, color="#1a1a1a", fontweight="bold")

        ax.set_yticks(range(len(wf_rows)), [lbl for lbl, _ in wf_rows])
        ax.set_ylim(len(wf_rows) - 0.35, -1.05)
        ax.set_xlim(x_min - 0.10 * span, x_max + 0.56 * span)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(
            lambda v, _pos: f"₺{(np.expm1(v) / 1e6):.2f}M".replace(".", ",") if tr else f"₺{(np.expm1(v) / 1e6):.2f}M"
        ))
        ax.set_xlabel(f"Fiyat (log ölçek, ₺) · Gerçek ilan: {act_tl_s}" if tr else f"Price (log scale, ₺) · Actual listing: {act_tl_s}")
        ax.set_title(f"{ex['model']} · {int(ex['gb_year'])} ({'medyan hata örneği' if tr else 'median-error example'})", fontsize=10)
        _save_fig(fig, fig_dir / f"{lang}-12-shap-waterfall.png", dpi=300)

        # 13-spearman (compact 8x8 useful numeric correlation matrix)
        sp_core = site_data["drivers"]["spearman_core"]
        sp_keys = sp_core["keys"]
        sp_mat = np.asarray(sp_core["matrix"], dtype=float)
        sp_names = {
            "price": ("Fiyat", "Price"),
            "vehicle_age": ("Yaş", "Age"),
            "gb_mileage": ("Kilometre", "Mileage"),
            "power_hp_val": ("Güç (hp)", "Power (hp)"),
            "engine_cc_val": ("Hacim (cc)", "Engine (cc)"),
            "count_painted": ("Boyalı parça", "Painted panels"),
            "count_changed": ("Değişen parça", "Changed panels"),
            "is_heavy_damaged": ("Ağır hasar", "Heavy damage"),
        }
        sp_lbls = [sp_names[k][0 if tr else 1] for k in sp_keys]
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        im = ax.imshow(sp_mat, cmap="RdYlGn", vmin=-1, vmax=1)
        ax.set_xticks(np.arange(len(sp_lbls)), sp_lbls, rotation=32, ha="right", fontsize=8.5)
        ax.set_yticks(np.arange(len(sp_lbls)), sp_lbls, fontsize=8.5)
        for i in range(len(sp_keys)):
            for j in range(len(sp_keys)):
                val = sp_mat[i, j]
                txt_col = "white" if abs(val) > 0.6 else "#1a1a1a"
                val_str = f"{val:.2f}".replace(".", ",") if tr else f"{val:.2f}"
                ax.text(j, i, val_str, ha="center", va="center", fontsize=7.5, color=txt_col)
        fig.colorbar(im, ax=ax, shrink=0.82, label="Spearman ρ")
        ax.set_title("Fiyat ve temel sayısal özniteliklerde Spearman korelasyonu" if tr else "Spearman correlation across price and key numeric features", fontsize=10)
        _save_fig(fig, fig_dir / f"{lang}-13-spearman.png")

        # 14-series-segment
        ss_rows = site_data["drivers"]["series_segment"]
        sers = sorted({r["series"] for r in ss_rows})
        segs = [s for s in ["B", "C", "D", "E", "F", "S"] if any(r["segment"] == s for r in ss_rows)]
        ss_map = {(r["series"], r["segment"]): r for r in ss_rows}
        mat_ss = np.full((len(sers), len(segs)), np.nan)
        for i, sr in enumerate(sers):
            for j, sg in enumerate(segs):
                if (sr, sg) in ss_map:
                    mat_ss[i, j] = ss_map[(sr, sg)]["median"] / 1e6
        fig, ax = plt.subplots(figsize=(5.6, 6.8))
        cmap_ss = plt.cm.YlGn.copy()
        cmap_ss.set_bad("#f3f1ec")
        im = ax.imshow(mat_ss, cmap=cmap_ss, aspect="auto")
        ax.set_xticks(np.arange(len(segs)), segs, fontsize=9)
        ax.set_yticks(np.arange(len(sers)), sers, fontsize=8)
        for i, sr in enumerate(sers):
            for j, sg in enumerate(segs):
                cell = ss_map.get((sr, sg))
                if cell:
                    v_m = cell["median"] / 1e6
                    dot = " •" if cell["n"] == 1 else ""
                    v_txt = (f"{v_m:.2f}".replace(".", ",") if tr else f"{v_m:.2f}") + dot
                    ax.text(j, i, v_txt, ha="center", va="center", fontsize=7.5, color="#1a1a1a")
        fig.colorbar(im, ax=ax, shrink=0.72, label="Medyan fiyat (₺M)" if tr else "Median price (₺M)")
        ax.set_title("Seri × segment medyan fiyat (• = tek ilan)" if tr else "Series × segment median price (• = single listing)", fontsize=10)
        _save_fig(fig, fig_dir / f"{lang}-14-series-segment.png")

        # 15-error-hist
        rh = site_data["errors"]["residual_hist"]
        xs_rh = np.array([rh["lo"] + (i + 0.5) * rh["step"] for i in range(len(rh["counts"]))])
        fig, ax = plt.subplots(figsize=(6.6, 3.3))
        ax.axvspan(-10, 10, color="#86857e", alpha=0.14, label="±%10 bandı" if tr else "±10% band")
        ax.axvline(0, color="#b91c1c", ls="--", lw=1.2)
        ax.bar(xs_rh, rh["counts"], width=rh["step"] * 0.88, color=ACCENT)
        ax.set_xlabel("Artık % = (gerçek − tahmin) / gerçek" if tr else "Residual % = (actual − pred) / actual")
        ax.set_ylabel("İlan sayısı" if tr else "Listings")
        ax.set_title(
            f"OOF artık dağılımı (dışarıda: {rh['below']} < -%35 · {rh['above']} > +%35)"
            if tr else f"OOF residual distribution (outside: {rh['below']} < -35% · {rh['above']} > +35%)",
            fontsize=10,
        )
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        _save_fig(fig, fig_dir / f"{lang}-15-error-hist.png")

        # 16-pred-vs-true
        fig, ax = plt.subplots(figsize=(5.4, 4.6))
        hb = ax.hexbin(err_ctx["price"] / 1e6, err_ctx["pred"] / 1e6, gridsize=42, mincnt=1, bins="log", cmap="YlGn", extent=(0, 6.5, 0, 6.5))
        ax.plot([0, 6.5], [0, 6.5], "k--", lw=1.0)
        fig.colorbar(hb, ax=ax, label="log10(ilan)" if tr else "log10(listings)")
        ax.set(xlim=(0, 6.5), ylim=(0, 6.5), xlabel="Gerçek fiyat (₺M)" if tr else "Actual price (₺M)", ylabel="Kat dışı tahmin (₺M)" if tr else "OOF prediction (₺M)")
        r2_s = f"{site_data['errors']['summary']['r2_price']:.4f}".replace(".", ",") if tr else f"{site_data['errors']['summary']['r2_price']:.4f}"
        ax.set_title(f"Tahmin vs Gerçek (R² = {r2_s})" if tr else f"Predicted vs Actual (R² = {r2_s})", fontsize=10)
        _save_fig(fig, fig_dir / f"{lang}-16-pred-vs-true.png")

        # 17-n-vs-error
        nve = site_data["errors"]["n_vs_error"]
        pts_nv = np.asarray(nve["points"], dtype=float)
        cap_nv = float(nve["cap"])
        many_m = (pts_nv[:, 0] >= 5) & (pts_nv[:, 1] <= cap_nv)
        few_m = (pts_nv[:, 0] < 5) & (pts_nv[:, 1] <= cap_nv)
        over_m = pts_nv[:, 1] > cap_nv
        fig, ax = plt.subplots(figsize=(7.2, 3.7))
        ax.scatter(pts_nv[many_m, 0], pts_nv[many_m, 1], s=14, alpha=0.45, color=ACCENT, linewidths=0, label="model (5+ ilan)" if tr else "model (5+ listings)")
        ax.scatter(pts_nv[few_m, 0], pts_nv[few_m, 1], s=18, facecolors="none", edgecolors=ACCENT, linewidths=0.9, label="model (1–4 ilan: gürültülü)" if tr else "model (1–4 listings: noisy)")
        if over_m.any():
            ax.scatter(pts_nv[over_m, 0], np.full(over_m.sum(), cap_nv + 1.5), s=22, marker="^", color="#86857e", label=f"%{cap_nv:.0f} üstü: {int(over_m.sum())} model" if tr else f"above {cap_nv:.0f}%: {int(over_m.sum())} models")
        bx = [b["x"] for b in nve["buckets"]]
        by = [b["y"] for b in nve["buckets"]]
        ax.plot(bx, by, "o-", color="#b91c1c", lw=2.0, ms=5.5, label="kova medyanı" if tr else "bucket median")
        for x_b, y_b in zip(bx, by):
            lbl_b = f"%{y_b:.1f}".replace(".", ",") if tr else f"{y_b:.1f}%"
            ax.text(x_b, y_b + 1.3, lbl_b, ha="center", va="bottom", fontsize=8, color="#b91c1c", fontweight="bold")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000], ["1", "2", "5", "10", "20", "50", "100", "200", "500", "1.000" if tr else "1,000"])
        ax.set_ylim(0, cap_nv + 4)
        ax.set(xlabel="Modeldeki ilan sayısı (log)" if tr else "Listings per model (log)", ylabel="Model başına medyan hata (%)" if tr else "Median error per model (%)")
        ax.set_title("Emsali az olan modelde hata büyük" if tr else "Fewer comparables, larger error", fontsize=10)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
        _save_fig(fig, fig_dir / f"{lang}-17-n-vs-error.png")

        # 18-shap-dependence (age, mileage, power dependence curves with 20-quantile red median)
        sh_vals = shap_ctx["values"]
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=True)
        dep_items = [
            ("vehicle_age", "Yaş (yıl)" if tr else "Age (years)"),
            ("gb_mileage", "Kilometre (bin)" if tr else "Mileage (k km)"),
            ("power_hp_val", "Güç (hp)" if tr else "Power (hp)"),
        ]
        for ax, (col, xlab) in zip(axes, dep_items):
            xv = listings[col].to_numpy(dtype=float)
            shown_x = xv / 1e3 if col == "gb_mileage" else xv
            eff = 100 * np.expm1(sh_vals[col].to_numpy())
            ax.scatter(shown_x, eff, s=3, alpha=0.07, color=ACCENT, linewidths=0, rasterized=True)
            ax.axhline(0, color="#666", lw=0.8)
            qbin = pd.qcut(pd.Series(shown_x), 20, duplicates="drop")
            ax.plot(pd.Series(shown_x).groupby(qbin, observed=True).median(), pd.Series(eff).groupby(qbin, observed=True).median(), color="#b91c1c", lw=1.6)
            ax.set_xlabel(xlab)
        axes[0].set_ylabel("Fiyattaki karşılığı (%)" if tr else "Price effect (%)")
        fig.suptitle("Öznitelik değeri ve SHAP etkisi (kat dışı)" if tr else "Feature value vs SHAP price effect (OOF)", fontsize=10)
        _save_fig(fig, fig_dir / f"{lang}-18-shap-dependence.png")

        # 19-shap-km-age
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        img_ka = ax.scatter(listings["gb_mileage"].to_numpy(dtype=float) / 1e3, sh_vals["gb_mileage"].to_numpy(), c=listings["vehicle_age"].to_numpy(dtype=float), s=4, cmap="viridis", alpha=0.45, linewidths=0, rasterized=True)
        fig.colorbar(img_ka, ax=ax, label="Yaş (yıl)" if tr else "Age (years)")
        ax.axhline(0, color="#666", lw=0.8)
        ax.set(xlabel="Kilometre (bin)" if tr else "Mileage (k km)", ylabel="Kilometre SHAP katkısı (log)" if tr else "Mileage SHAP contribution (log)")
        ax.set_title("Aynı kilometrede farklı yaş: km'nin SHAP katkısı" if tr else "Mileage SHAP effect by vehicle age", fontsize=10)
        _save_fig(fig, fig_dir / f"{lang}-19-shap-km-age.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build clean site_data.json and bilingual PNG figures")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory (default: reports/)")
    ap.add_argument("--skip-figures", action="store_true", help="Skip generating PNG figures")
    args = ap.parse_args(argv)

    baselines, digests = load_baselines()
    all_rows = data.add_features(data.load_rows(latest_only=False))
    raw_listings = data.load_rows()
    listings = data.add_features(raw_listings)
    model_table = listings[data.FEATURES + ["price"]]
    cv_folds = folds.make_folds(len(model_table))
    oof = model.base_oof(listings)

    overview, cleaning_sec, raw_ctx = compute_overview_and_cleaning(all_rows, raw_listings, listings)
    drivers_sec = compute_drivers(listings)
    model_sec, _final, final_trees = compute_model_section(listings, model_table, cv_folds, oof)
    errors_sec, err_ctx = compute_errors_section(listings, model_table, oof)
    shap_sec, shap_ctx = compute_shap_section(listings, model_table, cv_folds, oof, final_trees)

    site_data = {
        "_meta": {
            "schema_version": 2,
            "baseline_digests": digests,
            "data_period": {
                "start": overview["date_start"],
                "end": overview["date_end"],
                "snapshots": overview["snapshots"],
            },
        },
        "overview": overview,
        "cleaning": cleaning_sec,
        "drivers": drivers_sec,
        "model": model_sec,
        "errors": errors_sec,
        "shap": shap_sec,
        "figures": {"business": BUSINESS_SLUGS, "technical": TECHNICAL_SLUGS},
    }

    assert_baseline_crosscheck(site_data, baselines)
    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / "site_data.json"
    out_json.write_text(json.dumps(site_data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    if not args.skip_figures:
        generate_figures(args.out / "figures", site_data, listings, raw_ctx, err_ctx, shap_ctx)

    print(f"Wrote {out_json} ({out_json.stat().st_size:,} bytes)")
    if not args.skip_figures:
        print(f"Wrote {2 * len(TECHNICAL_SLUGS)} PNG figures in {args.out / 'figures'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
