"""
build_reports.py
Pure renderer turning reports/site_data.json + co-located TR/EN YAML templates
into reports/business.{tr,en}.md and reports/technical.{tr,en}.md.

Zero DB/cache access; enforces directional semantic gates and strict TR/EN parity.

Usage:
    python tools/build_reports.py [--data PATH] [--templates DIR] [--out DIR]
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "reports" / "site_data.json"
DEFAULT_TEMPLATES = ROOT / "reports" / "templates"
DEFAULT_OUT = ROOT / "reports"

PLACEHOLDER_RE = re.compile(r"\{\{([a-z0-9_]+)\}\}")
FIGURE_LINE_RE = re.compile(r"^!\[([^\]]*)\]\(figures/(?:tr|en)-[a-z0-9-]+\.png\)$")


def check_semantic_gates(site_data):
    """Raises ValueError if key directional claims in prose no longer hold on site_data."""
    comp = site_data["model"]["comparison"]
    if not comp["lightgbm"]["mae"] < comp["baseline_model_year"]["mae"]:
        raise ValueError("Semantic gate failed: lightgbm MAE must beat comparable-median baseline")

    iv = site_data["errors"]["interval"]
    if iv["scale"]["coverage_pct"] < 88.0:
        raise ValueError("Semantic gate failed: scale interval coverage must stay >= 88%")
    if not iv["scale"]["no_comparable_pct"] > iv["single"]["no_comparable_pct"]:
        raise ValueError("Semantic gate failed: scale model must outperform fixed margin on comparable-less cars")

    hed = site_data["drivers"]["hedonic"]["terms"]
    for term in ("age", "km100k", "heavy_damage", "changed", "painted"):
        if hed[term]["model_control"]["pct"] >= 0:
            raise ValueError(f"Semantic gate failed: hedonic term {term} must be negative")

    sp = site_data["shap"]["spearman"]
    if not (sp["age"] < -0.8 and sp["mileage"] < -0.8 and sp["power"] > 0.7):
        raise ValueError("Semantic gate failed: SHAP directional Spearman checks out of bounds")

    fwd = site_data["errors"]["forward_test"]
    if not (fwd["mape"] > comp["lightgbm"]["mape"] and fwd["scale_coverage_pct"] < iv["scale"]["coverage_pct"]):
        raise ValueError("Semantic gate failed: forward test must show higher error / lower coverage than OOF")

    abl = site_data["model"]["brand_ablation"]
    if abs(abl["brand_series_model"]["mae"] - abl["series_model"]["mae"]) >= 500:
        raise ValueError("Semantic gate failed: adding brand to series+model moved MAE by >= 500 TL")


def _int_fmt(v, lang):
    s = f"{int(round(v)):,}"
    return s.replace(",", ".") if lang == "tr" else s


def _dec_fmt(v, digits, lang):
    s = f"{float(v):.{digits}f}"
    return s.replace(".", ",") if lang == "tr" else s


def _pct(v, digits, lang):
    num = _dec_fmt(v, digits, lang)
    return f"%{num}" if lang == "tr" else f"{num}%"


def _spct(v, digits, lang):
    val = float(v)
    sign = "−" if val < 0 else "+"
    num = _dec_fmt(abs(val), digits, lang)
    return f"{sign}%{num}" if lang == "tr" else f"{sign}{num}%"


def _tl(v, lang):
    return f"₺{_int_fmt(v, lang)}"


def _tlk(v, lang):
    return f"₺{_int_fmt(round(float(v) / 1e3), lang)}K"


def _stlk(v, lang):
    val = float(v)
    sign = "−" if val < 0 else "+"
    return f"{sign}₺{_int_fmt(round(abs(val) / 1e3), lang)}K"


def _tlm(v, digits, lang):
    return f"₺{_dec_fmt(float(v) / 1e6, digits, lang)}M"


def format_context(site_data, lang):
    """Formats every template placeholder strictly from site_data for lang in ('tr', 'en')."""
    ov = site_data["overview"]
    cl = site_data["cleaning"]
    dr = site_data["drivers"]
    hed = dr["hedonic"]
    terms = hed["terms"]
    md = site_data["model"]
    comp = md["comparison"]
    tiers = md["baseline_tiers"]
    ovb = md["overall_vs_baseline"]
    smb = md["same_listing_vs_baseline"]
    abl = md["brand_ablation"]
    lofo = md["lofo"]
    er = site_data["errors"]
    iv = er["interval"]
    fwd = er["forward_test"]
    sh = site_data["shap"]
    lg = {r["key"]: r for r in sh["groups"]}
    mc = {r["key"]: r for r in sh["model_comparison"]["shares"]}
    ex = sh["example"]
    shown_map = {r["shown"]: r["observed_pct"] for r in iv["hit_probability"]["by_shown"]}
    comp_map = {r["bucket"]: r["large_pct"] for r in er["comparable_buckets"]}
    qs = {r["quarter"]: r for r in er["by_quartile"]}
    cov_q = iv["coverage_by_quartile"]
    ladder = hed["ladder"]
    parts = hed["variance_parts"]
    age_steps = {(r["from"], r["to"]): r for r in hed["age_steps"]}
    p_counts = {r["count"]: r for r in hed["panel_counts"]["painted"]}

    tr = lang == "tr"

    group_names = {
        "vehicle_age": "Yaş (yıl)" if tr else "Age (years)",
        "engine": "Motor (hp + cc)" if tr else "Engine (hp + cc)",
        "gb_mileage": "Kilometre" if tr else "Mileage",
        "model_series": "Araç modeli + seri" if tr else "Car model + series",
        "damage": "Hasar (13 kolon)" if tr else "Damage (13 columns)",
        "segment": "Segment",
        "kb_body_type": "Kasa tipi" if tr else "Body type",
        "kb_transmission": "Vites" if tr else "Transmission",
        "kb_fuel": "Yakıt" if tr else "Fuel",
        "kb_drivetrain": "Çekiş" if tr else "Drivetrain",
        "brand": "Marka" if tr else "Brand",
    }

    kept = cl["columns_kept"]
    tbl_kept_features = "\n".join([
        "| tür | adet | kolonlar |" if tr else "| kind | count | columns |",
        "|---|---:|---|",
        f"| {'Sayısal' if tr else 'Numeric'} | {kept['numeric']} | " + ", ".join(f"`{c}`" for c in kept["numeric_cols"]) + " |",
        f"| {'Kategorik' if tr else 'Categorical'} | {kept['categorical']} | " + ", ".join(f"`{c}`" for c in kept["categorical_cols"]) + " |",
        f"| {'Metin (TF-IDF+SVD)' if tr else 'Text (TF-IDF+SVD)'} | {kept['text']} | " + ", ".join(f"`{c}`" for c in kept["text_cols"]) + " |",
    ])

    drop_reasons = {
        "quasi_constant": "Yarı-sabit (en sık değer ≥ %99)" if tr else "Quasi-constant (top share ≥ 99%)",
        "twin": "`kb_` / `gb_` çift kaynak ikizi" if tr else "Duplicate `kb_` / `gb_` twin",
        "identity": "Kimlik / metin / zaman" if tr else "Identity / free-text / date",
        "mostly_missing": "Eksik > %40" if tr else "Missing > 40%",
        "block": "Birlikte eksik katalog bloğu" if tr else "Co-missing catalog block",
        "derived": "Türetilmiş / özet tekrar" if tr else "Derived / summary duplicate",
        "not_added": "Ek sinyalsiz / kapsam dışı" if tr else "Unselected catalog attribute",
    }
    tbl_dropped_groups = "\n".join(
        ["| grup | gerekçe | kolon | örnek kolonlar |" if tr else "| group | reason | cols | sample columns |", "|---|---|---:|---|"]
        + [
            f"| {g['code']} | {drop_reasons[g['key']]} | {g['count']} | "
            + ", ".join(f"`{c}`" for c in g["examples"])
            + (" …" if g["count"] > len(g["examples"]) else "")
            + " |"
            for g in cl["dropped_groups"]
        ]
    )

    hed_labels = [
        ("age", "Yaş (+1 yıl)" if tr else "Age (+1 year)"),
        ("I(age ** 2)", "Yaş²" if tr else "Age²"),
        ("km100k", "Kilometre (+100 bin)" if tr else "Mileage (+100k km)"),
        ("I(km100k ** 2)", "Kilometre²" if tr else "Mileage²"),
        ("age:km100k", "Yaş × km" if tr else "Age × km"),
        ("heavy_damage", "Ağır hasar kaydı" if tr else "Heavy damage record"),
        ("painted", "Boyalı parça (her biri)" if tr else "Painted panel (each)"),
        ("changed", "Değişen parça (her biri)" if tr else "Changed panel (each)"),
        ("hp100", "+100 hp güç" if tr else "+100 hp power"),
        ("litre", "+1 litre hacim" if tr else "+1 litre engine"),
    ]
    def _ci(cell):
        return f"{_spct(cell['pct'], 2, lang)} [{_spct(cell['lo'], 2, lang)}, {_spct(cell['hi'], 2, lang)}]"
    tbl_hedonic_full = "\n".join(
        ["| terim | segment kontrolü [%95 GA] | araç modeli kontrolü [%95 GA] |" if tr else "| term | segment control [95% CI] | car-model control [95% CI] |", "|---|---:|---:|"]
        + [f"| {lbl} | {_ci(terms[k]['segment_control'])} | {_ci(terms[k]['model_control'])} |" for k, lbl in hed_labels]
    )

    tier_rows = [
        ("model + yıl" if tr else "model + year", tiers["key_year"]),
        ("model (tüm yıllar)" if tr else "model (all years)", tiers["key"]),
        ("genel medyan" if tr else "global median", tiers["overall"]),
    ]
    tbl_baseline_tiers = "\n".join(
        ["| basamak | ilan | pay | MAPE | MAE | R² |" if tr else "| tier | listings | share | MAPE | MAE | R² |", "|---|---:|---:|---:|---:|---:|"]
        + [
            f"| {lbl} | {_int_fmt(r['n'], lang)} | {_pct(r['share_pct'], 2, lang)} | {_pct(r['mape'], 2, lang)} | {_tlk(r['mae'], lang)} | {_dec_fmt(r['r2'], 4, lang)} |"
            for lbl, r in tier_rows
        ]
    )

    abl_rows = [
        ("yalnız marka" if tr else "brand only", abl["brand_only"]),
        ("seri + model" if tr else "series + model", abl["series_model"]),
        ("marka + seri + model" if tr else "brand + series + model", abl["brand_series_model"]),
    ]
    tbl_brand_ablation = "\n".join(
        ["| kimlik kolonları | MAPE | MAE | R² |" if tr else "| identity inputs | MAPE | MAE | R² |", "|---|---:|---:|---:|"]
        + [f"| {lbl} | {_pct(r['mape'], 2, lang)} | {_tl(r['mae'], lang)} | {_dec_fmt(r['r2'], 4, lang)} |" for lbl, r in abl_rows]
    )

    bands = er["bands"]
    band_rows = [
        ("≤ %5" if tr else "≤ 5%", bands["le_5"]),
        ("%5 – %10" if tr else "5% – 10%", bands["5_10"]),
        ("%10 – %20" if tr else "10% – 20%", bands["10_20"]),
        ("> %20" if tr else "> 20%", bands["gt_20"]),
    ]
    tbl_error_bands = "\n".join(
        ["| \\|artık\\| bandı | ilan | pay |" if tr else "| \\|residual\\| band | listings | share |", "|---|---:|---:|"]
        + [f"| {lbl} | {_int_fmt(r['n'], lang)} | {_pct(r['pct'], 1, lang)} |" for lbl, r in band_rows]
    )

    tbl_comp_buckets = "\n".join(
        ["| aynı model+yılda ilan | ilan | büyük hata (>%20) | fazla tahmin | düşük tahmin |" if tr else "| listings in model+year cell | listings | large error (>20%) | over-pred | under-pred |", "|---|---:|---:|---:|---:|"]
        + [
            f"| {r['bucket']} | {_int_fmt(r['n'], lang)} | {_pct(r['large_pct'], 1, lang)} | {_pct(r['over_pct'], 1, lang)} | {_pct(r['under_pct'], 1, lang)} |"
            for r in er["comparable_buckets"]
        ]
    )

    tbl_extreme_errors = "\n".join(
        ["| araç | yıl | km | ilan fiyatı | tahmin | artık | emsal |" if tr else "| car | year | km | asking | predicted | residual | comparables |", "|---|---:|---:|---:|---:|---:|---:|"]
        + [
            f"| {r['brand']} {r['model']} | {r['year']} | {_int_fmt(r['km'], lang)} | {_tl(r['actual'], lang)} | {_tl(r['pred'], lang)} | {_spct(r['resid_pct'], 1, lang)} | {r['comparables']} |"
            for r in er["extreme_examples"]
        ]
    )

    qb = er["quartile_bounds"]
    q_ranges = [
        f"< {_tlm(qb[0], 2, lang)}",
        f"{_tlm(qb[0], 2, lang)} – {_tlm(qb[1], 2, lang)}",
        f"{_tlm(qb[1], 2, lang)} – {_tlm(qb[2], 2, lang)}",
        f"> {_tlm(qb[2], 2, lang)}",
    ]
    tbl_cov_quartile = "\n".join(
        ["| çeyrek | tahmin bandı | eski tek pay (%90) | ölçek modeli (%90) |" if tr else "| quartile | predicted band | single margin (90%) | scale model (90%) |", "|---|---|---:|---:|"]
        + [
            f"| {q} | {rng} | {_pct(cov_q[q]['single_pct'], 1, lang)} | {_pct(cov_q[q]['scale_pct'], 1, lang)} |"
            for q, rng in zip(("Q1", "Q2", "Q3", "Q4"), q_ranges)
        ]
    )

    tbl_hit_shown = "\n".join(
        ["| güven puanı | ilan | ±%10 gerçekleşen isabet |" if tr else "| confidence score | listings | observed ±10% hit |", "|---|---:|---:|"]
        + [
            f"| {('10’da ' + str(r['shown'])) if tr else (str(r['shown']) + ' out of 10')} | {_int_fmt(r['n'], lang)} | {_pct(r['observed_pct'], 1, lang)} |"
            for r in iv["hit_probability"]["by_shown"]
        ]
    )

    tbl_shap_groups = "\n".join(
        ["| öznitelik grubu | ortalama \\|SHAP\\| (log) | pay | fiyatta tipik etki |" if tr else "| feature group | mean \\|SHAP\\| (log) | share | typical price effect |", "|---|---:|---:|---:|"]
        + [
            f"| {group_names[r['key']]} | {_dec_fmt(r['mean_abs'], 4, lang)} | {_pct(r['share_pct'], 1, lang)} | {_pct(r['typical_pct'], 1, lang)} |"
            for r in sh["groups"]
        ]
    )

    tbl_shap_models = "\n".join(
        ["| öznitelik grubu | LightGBM (final) | CatBoost (SVD) |" if tr else "| feature group | LightGBM (final) | CatBoost (SVD) |", "|---|---:|---:|"]
        + [
            f"| {group_names[r['key']]} | {_pct(r['lightgbm_pct'], 1, lang)} | {_pct(r['catboost_pct'], 1, lang)} |"
            for r in sh["model_comparison"]["shares"]
        ]
    )

    waterfall_labels = {
        **group_names,
        "power_hp_val": "Güç (hp)" if tr else "Power (hp)",
        "engine_cc_val": "Hacim (cc)" if tr else "Engine (cc)",
        "is_heavy_damaged": "Ağır hasar" if tr else "Heavy damage",
        "door_painted": "Kapı (boyalı)" if tr else "Door (painted)",
        "door_changed": "Kapı (değişen)" if tr else "Door (changed)",
        "hood_painted": "Kaput (boyalı)" if tr else "Hood (painted)",
        "hood_changed": "Kaput (değişen)" if tr else "Hood (changed)",
        "roof_painted": "Tavan (boyalı)" if tr else "Roof (painted)",
        "roof_changed": "Tavan (değişen)" if tr else "Roof (changed)",
        "trunk_painted": "Bagaj (boyalı)" if tr else "Trunk (painted)",
        "trunk_changed": "Bagaj (değişen)" if tr else "Trunk (changed)",
        "fender_painted": "Çamurluk (boyalı)" if tr else "Fender (painted)",
        "fender_changed": "Çamurluk (değişen)" if tr else "Fender (changed)",
        "bumper_painted": "Tampon (boyalı)" if tr else "Bumper (painted)",
        "bumper_changed": "Tampon (değişen)" if tr else "Bumper (changed)",
    }
    wf_rows = [
        f"| **{'Taban (eğitim ortalaması)' if tr else 'Base (fold average)'}** | {_dec_fmt(ex['base_log'], 4, lang)} | ×{_dec_fmt(1.0, 3, lang)} | - | **{_tl(ex['base_price'], lang)}** |"
    ] + [
        f"| {waterfall_labels.get(r['key'], r['key'])} | "
        f"{'+' if r['phi'] >= 0 else '−'}{_dec_fmt(abs(r['phi']), 4, lang)} | "
        f"×{_dec_fmt(r['factor'], 3, lang)} | "
        f"{_stlk(r['delta_tl'], lang)} ({_spct((r['factor'] - 1.0) * 100.0, 1, lang)}) | "
        f"{_tl(r['cum_tl'], lang)} |"
        for r in ex["top_items"]
    ] + [
        f"| {('Diğer (' + str(ex['other_count']) + ' kalem)') if tr else ('Other (' + str(ex['other_count']) + ' features)')} | "
        f"{'+' if ex['other_phi'] >= 0 else '−'}{_dec_fmt(abs(ex['other_phi']), 4, lang)} | "
        f"×{_dec_fmt(ex['other_factor'], 3, lang)} | "
        f"{_stlk(ex['other_delta_tl'], lang)} ({_spct((ex['other_factor'] - 1.0) * 100.0, 1, lang)}) | "
        f"{_tl(ex['pred_price'], lang)} |",
        f"| **{'Final tahmin' if tr else 'Final prediction'}** | "
        f"**{_dec_fmt(ex['base_log'] + ex['contribution_sum_log'], 4, lang)}** | "
        f"**×{_dec_fmt(math.exp(ex['contribution_sum_log']), 3, lang)}** | "
        f"**{_stlk(ex['pred_price'] - ex['base_price'], lang)} ({_spct((math.exp(ex['contribution_sum_log']) - 1.0) * 100.0, 1, lang)})** | "
        f"**{_tl(ex['pred_price'], lang)}** |",
    ]
    tbl_shap_waterfall = "\n".join(
        ["| adım / öznitelik | SHAP (log) | çarpan | fiyata etki | kümülatif fiyat |" if tr else "| step / feature | SHAP (log) | multiplier | price impact | running price |", "|---|---:|---:|---:|---:|"]
        + wf_rows
    )

    ci_lo, ci_hi = fwd["mape_diff_ci"]
    ci_str = f"[{_dec_fmt(ci_lo, 2, lang)}, {_dec_fmt(ci_hi, 2, lang)}]"
    brand_diff = abs(abl["brand_series_model"]["mae"] - abl["series_model"]["mae"])

    return {
        "lang": lang,
        "date_start": ov["date_start"],
        "date_end": ov["date_end"],
        "n_snapshots": str(ov["n_snapshots"]),
        "n_raw": _int_fmt(ov["n_raw"], lang),
        "n_listings": _int_fmt(ov["n_listings"], lang),
        "bmw_n": _int_fmt(ov["brands"]["bmw"], lang),
        "audi_n": _int_fmt(ov["brands"]["audi"], lang),
        "n_features": str(ov["n_features"]),
        "raw_columns": str(ov["raw_columns"]),
        "raw_in_model": str(ov["raw_columns_in_model"]),
        "raw_dropped": str(ov["raw_columns_dropped"]),
        "seen_again_n": _int_fmt(ov["dedup"]["seen_again"], lang),
        "plate_dropped": str(ov["dedup"]["plate_dropped"]),
        "price_at_cap": str(ov["dedup"]["price_at_cap"]),
        "max_age": str(ov["dedup"]["max_age"]),
        "old_age": "18",
        "price_median_m": _tlm(ov["price"]["median"], 2, lang),
        "price_mean_m": _tlm(ov["price"]["mean"], 2, lang),
        "price_cap_m": _tlm(ov["price"]["cap"], 1, lang),
        "q1_bound_m": _tlm(er["quartile_bounds"][0], 2, lang),
        "q3_bound_m": _tlm(er["quartile_bounds"][2], 2, lang),
        "cc_ranged_n": _int_fmt(cl["engine_rule"]["cc_ranged_n"], lang),
        "hp_ranged_n": _int_fmt(cl["engine_rule"]["hp_ranged_n"], lang),
        "cc_gap_upper": _dec_fmt(cl["engine_rule"]["cc_gap_upper"], 1, lang),
        "cc_gap_mid": _dec_fmt(cl["engine_rule"]["cc_gap_mid"], 1, lang),
        "hp_gap_mid": _dec_fmt(cl["engine_rule"]["hp_gap_mid"], 1, lang),
        "hp_gap_upper": _dec_fmt(cl["engine_rule"]["hp_gap_upper"], 1, lang),
        "panel_unspec_pct": _pct(cl["damage_unspecified"]["panel_pct"], 1, lang),
        "heavy_unspec_pct": _pct(cl["damage_unspecified"]["heavy_damage_pct"], 1, lang),
        "all_unspecified_n": _int_fmt(cl["damage_unspecified"]["all_unspecified_n"], lang),
        "skew_raw": _dec_fmt(dr["brand_compare"]["cliffs_delta"] * 0 + ov["price"]["skew_raw"], 2, lang),
        "skew_log": _dec_fmt(ov["price"]["skew_log"], 2, lang),
        "theils_s_given_m": _dec_fmt(dr["association"]["theils_series_given_model"], 3, lang),
        "theils_m_given_s": _dec_fmt(dr["association"]["theils_model_given_series"], 3, lang),
        "raw_g_seg": str(dr["association"]["raw_g_segment_listings"]),
        "spearman_age_km": _dec_fmt(dr["association"]["spearman_age_mileage"], 3, lang),
        "hedonic_n": _int_fmt(hed["n"], lang),
        "hedonic_clusters": _int_fmt(hed["clusters"], lang),
        "center_age": str(hed["center"]["age"]),
        "center_km": _int_fmt(hed["center"]["km"], lang),
        "r2_id_seg": _dec_fmt(ladder["identity_segment"]["r2_out_of_fold"], 2, lang),
        "r2_id_model": _dec_fmt(ladder["identity_model"]["r2_out_of_fold"], 2, lang),
        "r2_id_full": _dec_fmt(ladder["identity_full"]["r2_out_of_fold"], 2, lang),
        "r2_cond": _dec_fmt(ladder["condition"]["r2_out_of_fold"], 2, lang),
        "r2_cond_eng": _dec_fmt(ladder["condition_engine"]["r2_out_of_fold"], 2, lang),
        "r2_seg_ctrl": _dec_fmt(ladder["segment_control"]["r2_out_of_fold"], 2, lang),
        "r2_mod_ctrl": _dec_fmt(ladder["model_control"]["r2_out_of_fold"], 2, lang),
        "r2_part_cond": _dec_fmt(parts["condition_only"], 4, lang),
        "r2_part_id": _dec_fmt(parts["identity_only"], 4, lang),
        "r2_part_shared": _dec_fmt(parts["shared"], 4, lang),
        "hed_age_pct": _spct(terms["age"]["model_control"]["pct"], 1, lang),
        "hed_km_pct": _spct(terms["km100k"]["model_control"]["pct"], 1, lang),
        "hed_heavy_pct": _spct(terms["heavy_damage"]["model_control"]["pct"], 1, lang),
        "hed_changed_pct": _spct(terms["changed"]["model_control"]["pct"], 1, lang),
        "hed_painted_pct": _spct(terms["painted"]["model_control"]["pct"], 1, lang),
        "hed_hp_pct": _spct(terms["hp100"]["model_control"]["pct"], 1, lang),
        "hed_lit_pct": _spct(terms["litre"]["model_control"]["pct"], 2, lang),
        "no_id_km_pct": _spct(terms["km100k"]["no_identity"]["pct"], 1, lang),
        "no_id_hp_pct": _spct(terms["hp100"]["no_identity"]["pct"], 1, lang),
        "age_step_5_10": _spct(age_steps[(5, 10)]["pct"], 1, lang),
        "age_step_15_20": _spct(age_steps[(15, 20)]["pct"], 1, lang),
        "painted_1_pct": _spct(p_counts[1]["pct"], 1, lang),
        "painted_5_pct": _spct(p_counts[5]["pct"], 1, lang),
        "base_mae_k": _tlk(ovb["baseline_mae"], lang),
        "lgb_mae_k": _tlk(ovb["model_mae"], lang),
        "gap_tl": _tlk(ovb["gap_tl"], lang),
        "gap_100_m": f"₺{_dec_fmt(ovb['gap_100_cars_m'], 0, lang)}M",
        "better_pct": _pct(ovb["improvement_pct"], 0, lang),
        "same_share_pct": _pct(smb["share_pct"], 1, lang),
        "same_base_mae": _tlk(smb["baseline_mae"], lang),
        "same_model_mae": _tlk(smb["model_mae"], lang),
        "same_gap_tl": _tlk(smb["gap_tl"], lang),
        "same_better_pct": _pct(smb["improvement_pct"], 0, lang),
        "tier_key_year_mae": _tlk(tiers["key_year"]["mae"], lang),
        "tier_key_mae": _tlk(tiers["key"]["mae"], lang),
        "tier_overall_m": _tlm(tiers["overall"]["mae"], 2, lang),
        "brand_diff_tl": _tl(brand_diff, lang),
        "final_trees": str(md["final_trees"]),
        "lgb_mae": _tl(comp["lightgbm"]["mae"], lang),
        "lgb_medae": _tl(comp["lightgbm"]["medae"], lang),
        "lgb_rmse": _tl(comp["lightgbm"]["rmse"], lang),
        "lgb_mape": _pct(comp["lightgbm"]["mape"], 2, lang),
        "lgb_r2": _dec_fmt(comp["lightgbm"]["r2"], 4, lang),
        "cbs_mae": _tl(comp["catboost_svd"]["mae"], lang),
        "cbs_medae": _tl(comp["catboost_svd"]["medae"], lang),
        "cbs_rmse": _tl(comp["catboost_svd"]["rmse"], lang),
        "cbs_mape": _pct(comp["catboost_svd"]["mape"], 2, lang),
        "cbs_r2": _dec_fmt(comp["catboost_svd"]["r2"], 4, lang),
        "cbn_mae": _tl(comp["catboost_native"]["mae"], lang),
        "cbn_medae": _tl(comp["catboost_native"]["medae"], lang),
        "cbn_rmse": _tl(comp["catboost_native"]["rmse"], lang),
        "cbn_mape": _pct(comp["catboost_native"]["mape"], 2, lang),
        "cbn_r2": _dec_fmt(comp["catboost_native"]["r2"], 4, lang),
        "base_mae": _tl(comp["baseline_model_year"]["mae"], lang),
        "base_medae": _tl(comp["baseline_model_year"]["medae"], lang),
        "base_rmse": _tl(comp["baseline_model_year"]["rmse"], lang),
        "base_mape": _pct(comp["baseline_model_year"]["mape"], 2, lang),
        "base_r2": _dec_fmt(comp["baseline_model_year"]["r2"], 4, lang),
        "ser_mae": _tl(comp["baseline_series_year"]["mae"], lang),
        "ser_medae": _tl(comp["baseline_series_year"]["medae"], lang),
        "ser_rmse": _tl(comp["baseline_series_year"]["rmse"], lang),
        "ser_mape": _pct(comp["baseline_series_year"]["mape"], 2, lang),
        "ser_r2": _dec_fmt(comp["baseline_series_year"]["r2"], 4, lang),
        "abl_brand_mape": _pct(abl["brand_only"]["mape"], 2, lang),
        "abl_sm_mape": _pct(abl["series_model"]["mape"], 2, lang),
        "abl_bsm_mape": _pct(abl["brand_series_model"]["mape"], 2, lang),
        "lofo_km_rmse": _tlk(lofo["gb_mileage"]["d_rmse"], lang),
        "lofo_km_mape": _dec_fmt(lofo["gb_mileage"]["d_mape"], 2, lang),
        "lofo_age_rmse": _tlk(lofo["vehicle_age"]["d_rmse"], lang),
        "lofo_age_mape": _dec_fmt(lofo["vehicle_age"]["d_mape"], 2, lang),
        "lofo_dmg_rmse": _tlk(lofo["damage"]["d_rmse"], lang),
        "lofo_dmg_mape": _dec_fmt(lofo["damage"]["d_mape"], 2, lang),
        "lofo_ms_rmse": _tlk(lofo["model_series"]["d_rmse"], lang),
        "lofo_ms_mape": _dec_fmt(lofo["model_series"]["d_mape"], 2, lang),
        "lofo_eng_rmse": _tl(lofo["engine"]["d_rmse"], lang),
        "lofo_eng_mape": _dec_fmt(lofo["engine"]["d_mape"], 3, lang),
        "oof_r2_log": _dec_fmt(er["summary"]["r2_log"], 4, lang),
        "cal_slope": _dec_fmt(er["summary"]["calibration_slope"], 4, lang),
        "abs_median_pct": _pct(er["summary"]["abs_resid_median_pct"], 2, lang),
        "within_10_pct": _pct(er["summary"]["within_10_pct"], 1, lang),
        "q1_med_pct": _pct(qs["Q1"]["median_abs_pct"], 1, lang),
        "q4_med_pct": _pct(qs["Q4"]["median_abs_pct"], 1, lang),
        "q4_tl_share": _pct(qs["Q4"]["tl_share_pct"], 1, lang),
        "q1_mae_k": _tlk(qs["Q1"]["mae"], lang),
        "q4_mae_k": _tlk(qs["Q4"]["mae"], lang),
        "large_n": _int_fmt(er["large_errors"]["n"], lang),
        "large_pct": _pct(er["large_errors"]["pct"], 1, lang),
        "large_comp1_pct": _pct(comp_map["1"], 1, lang),
        "large_comp100_pct": _pct(comp_map["100+"], 1, lang),
        "large_age18_pct": _pct(er["large_errors"]["age_18_plus_pct"], 1, lang),
        "large_fs_pct": _pct(er["large_errors"]["segment_f_s_pct"], 1, lang),
        "top100_under": str(er["large_errors"]["top100_under_n"]),
        "top100_sym": _dec_fmt(er["large_errors"]["top100_sym_under_mean"], 1, lang),
        "single_q": _dec_fmt(iv["single"]["q_all"], 4, lang),
        "single_lower_pct": _spct(iv["single"]["lower_pct"], 1, lang),
        "single_upper_pct": _spct(iv["single"]["upper_pct"], 1, lang),
        "single_cov": _pct(iv["single"]["coverage_pct"], 2, lang),
        "single_q1_cov": _pct(cov_q["Q1"]["single_pct"], 1, lang),
        "single_no_comp_cov": _pct(iv["single"]["no_comparable_pct"], 1, lang),
        "single_is": _dec_fmt(iv["single"]["interval_score"], 4, lang),
        "single_off_5": str(iv["single"]["input_groups_off_5"]),
        "scale_k": _dec_fmt(iv["scale"]["k"], 4, lang),
        "scale_cov": _pct(iv["scale"]["coverage_pct"], 2, lang),
        "scale_q1_cov": _pct(cov_q["Q1"]["scale_pct"], 1, lang),
        "scale_no_comp_cov": _pct(iv["scale"]["no_comparable_pct"], 1, lang),
        "scale_is": _dec_fmt(iv["scale"]["interval_score"], 4, lang),
        "scale_off_5": str(iv["scale"]["input_groups_off_5"]),
        "scale_width_med": _pct(iv["scale"]["width_median_pct"], 1, lang),
        "scale_narrower_pct": _pct(iv["scale"]["narrower_than_single_pct"], 1, lang),
        "hit_pred": _pct(iv["hit_probability"]["mean_predicted_pct"], 1, lang),
        "hit_obs": _pct(iv["hit_probability"]["mean_observed_pct"], 1, lang),
        "brier": _dec_fmt(iv["hit_probability"]["brier"], 4, lang),
        "brier_skill": _pct(iv["hit_probability"]["brier_skill_pct"], 1, lang),
        "shown_9_obs": _pct(shown_map[9], 1, lang),
        "shown_5_obs": _pct(shown_map[5], 1, lang),
        "fwd_train_until": fwd["train_until"],
        "fwd_test_snap": fwd["test_snap"],
        "fwd_train_n": _int_fmt(fwd["train_n"], lang),
        "fwd_test_n_fmt": _int_fmt(fwd["test_n"], lang),
        "fwd_oof_mape": _pct(fwd["oof_same_mape"], 2, lang),
        "fwd_mape": _pct(fwd["mape"], 2, lang),
        "fwd_mape_diff": _dec_fmt(fwd["mape_difference"], 2, lang),
        "fwd_diff_ci": ci_str,
        "fwd_scale_cov": _pct(fwd["scale_coverage_pct"], 1, lang),
        "fwd_scale_nocomp_cov": _pct(fwd["scale_no_comparable_coverage_pct"], 1, lang),
        "fwd_hit_pred": _pct(fwd["hit_mean_predicted_pct"], 1, lang),
        "fwd_hit_obs": _pct(fwd["hit_mean_observed_pct"], 1, lang),
        "fwd_signed_mean": _spct(fwd["signed_log_mean"], 1, lang),
        "fwd_signed_median": _spct(fwd["signed_log_median"], 1, lang),
        "shap_n": _int_fmt(sh["n_listings"], lang),
        "shap_additivity": f"{sh['additivity_max_gap']:.1e}",
        "sh_age_pct": _pct(lg["vehicle_age"]["share_pct"], 1, lang),
        "sh_age_typ": _pct(lg["vehicle_age"]["typical_pct"], 1, lang),
        "sh_eng_pct": _pct(lg["engine"]["share_pct"], 1, lang),
        "sh_eng_typ": _pct(lg["engine"]["typical_pct"], 1, lang),
        "sh_km_pct": _pct(lg["gb_mileage"]["share_pct"], 1, lang),
        "sh_km_typ": _pct(lg["gb_mileage"]["typical_pct"], 1, lang),
        "sh_ms_pct": _pct(lg["model_series"]["share_pct"], 1, lang),
        "sh_ms_typ": _pct(lg["model_series"]["typical_pct"], 1, lang),
        "sh_dmg_pct": _pct(lg["damage"]["share_pct"], 1, lang),
        "sh_dmg_typ": _pct(lg["damage"]["typical_pct"], 1, lang),
        "sh_seg_pct": _pct(lg["segment"]["share_pct"], 1, lang),
        "sh_seg_typ": _pct(lg["segment"]["typical_pct"], 1, lang),
        "sh_brand_abs": _dec_fmt(sh["brand_mean_abs"], 5, lang),
        "sh_age_km_pct": _pct(sh["age_mileage_share_pct"], 1, lang),
        "sp_age": _dec_fmt(sh["spearman"]["age"], 2, lang),
        "sp_km": _dec_fmt(sh["spearman"]["mileage"], 2, lang),
        "sp_hp": _dec_fmt(sh["spearman"]["power"], 2, lang),
        "age_ratio": _dec_fmt(sh["curves"]["age_ends_age_ratio"], 1, lang),
        "pred_ratio": _dec_fmt(sh["curves"]["age_ends_pred_ratio"], 1, lang),
        "km_young_med": _dec_fmt(sh["curves"]["km_band_young_median"], 3, lang),
        "km_old_med": _dec_fmt(sh["curves"]["km_band_old_median"], 3, lang),
        "lgb_sh_age": _pct(mc["vehicle_age"]["lightgbm_pct"], 1, lang),
        "lgb_sh_km": _pct(mc["gb_mileage"]["lightgbm_pct"], 1, lang),
        "cb_sh_age": _pct(mc["vehicle_age"]["catboost_pct"], 1, lang),
        "cb_sh_km": _pct(mc["gb_mileage"]["catboost_pct"], 1, lang),
        "corr_age_km": _dec_fmt(sh["model_comparison"]["corr_age_mileage"], 4, lang),
        "ex_model": ex["model"],
        "ex_year": str(ex["year"]),
        "ex_km": f"{_int_fmt(ex['mileage'], lang)} km",
        "ex_actual": _tl(ex["actual_price"], lang),
        "ex_pred": _tl(ex["pred_price"], lang),
        "ex_resid_pct": _pct(ex["abs_resid_pct"], 2, lang),
        "ex_base_log": _dec_fmt(ex["base_log"], 4, lang),
        "ex_base_tl": _tl(ex["base_price"], lang),
        "ex_sum_log": f"{'+' if ex['contribution_sum_log'] >= 0 else '−'}{_dec_fmt(abs(ex['contribution_sum_log']), 4, lang)}",
        "ex_sum_factor": f"×{_dec_fmt(math.exp(ex['contribution_sum_log']), 3, lang)}",
        "ex_sum_pct": _spct((math.exp(ex["contribution_sum_log"]) - 1.0) * 100.0, 1, lang),
        "gb_drivetrain_miss": _pct(cl["twin_highlight"]["gb_missing_pct"], 1, lang),
        "kb_drivetrain_miss": _pct(cl["twin_highlight"]["kb_missing_pct"], 1, lang),
        "band_le5_pct": _pct(bands["le_5"]["pct"], 1, lang),
        "band_5_10_pct": _pct(bands["5_10"]["pct"], 1, lang),
        "band_10_20_pct": _pct(bands["10_20"]["pct"], 1, lang),
        "band_gt20_pct": _pct(bands["gt_20"]["pct"], 1, lang),
        "tbl_kept_features": tbl_kept_features,
        "tbl_dropped_groups": tbl_dropped_groups,
        "tbl_hedonic_full": tbl_hedonic_full,
        "tbl_baseline_tiers": tbl_baseline_tiers,
        "tbl_brand_ablation": tbl_brand_ablation,
        "tbl_error_bands": tbl_error_bands,
        "tbl_comp_buckets": tbl_comp_buckets,
        "tbl_extreme_errors": tbl_extreme_errors,
        "tbl_cov_quartile": tbl_cov_quartile,
        "tbl_hit_shown": tbl_hit_shown,
        "tbl_shap_groups": tbl_shap_groups,
        "tbl_shap_models": tbl_shap_models,
        "tbl_shap_waterfall": tbl_shap_waterfall,
    }


def render_report(template, site_data, lang):
    """Renders one report template for lang ('tr' or 'en') with placeholder validation."""
    ctx = format_context(site_data, lang)
    lines = [f"# {template['title'][lang]}", ""]
    for sec in template["sections"]:
        block = sec[lang]
        lines.append(f"## {block['heading']}")
        lines.append("")
        lines.append(block["body"].rstrip())
        lines.append("")
    raw_text = "\n".join(lines).rstrip() + "\n"

    missing = sorted(set(PLACEHOLDER_RE.findall(raw_text)) - set(ctx))
    if missing:
        raise KeyError(f"Missing formatted placeholders: {missing}")

    rendered = PLACEHOLDER_RE.sub(lambda m: ctx[m.group(1)], raw_text)
    if "{{" in rendered or "}}" in rendered:
        raise ValueError("Unresolved template delimiters remain in rendered output")
    return rendered


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render bilingual business and technical reports from site_data.json")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to site_data.json")
    ap.add_argument("--templates", type=Path, default=DEFAULT_TEMPLATES, help="Templates folder")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output folder")
    args = ap.parse_args(argv)

    site_data = json.loads(args.data.read_text(encoding="utf-8"))
    check_semantic_gates(site_data)
    args.out.mkdir(parents=True, exist_ok=True)

    written = []
    for name in ("business", "technical"):
        tpl = yaml.safe_load((args.templates / f"{name}.yaml").read_text(encoding="utf-8"))
        for lang in ("tr", "en"):
            text = render_report(tpl, site_data, lang)
            out_path = args.out / f"{name}.{lang}.md"
            out_path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
            written.append(out_path.name)

    print(f"Wrote {', '.join(written)} in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
