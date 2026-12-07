"""
Build bilingual (TR/EN) 3-slide 4:3 landscape LinkedIn presentation decks
(HTML + inline SVG -> crisp 3-page vector PDF + individual 2x PNG slides)
directly from reports/site_data.json.

Sized at 1200x900 (exact 4:3) with large typography so every chart and label
stays effortlessly readable inside LinkedIn's Media modal with zero zoom and
zero black sidebars.

Usage:
    python tools/build_slides.py --export
"""
from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "reports" / "site_data.json"
DEFAULT_OUT = ROOT / "reports" / "infographic"

FONT = "Segoe UI Variable, Segoe UI, Inter, system-ui, sans-serif"

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
]


def _int_fmt(val: float, lang: str) -> str:
    s = f"{int(round(val)):,}"
    return s.replace(",", ".") if lang == "tr" else s


def _dec(val: float, digits: int, lang: str) -> str:
    s = f"{val:.{digits}f}"
    return s.replace(".", ",") if lang == "tr" else s


def _pct(val: float, digits: int, lang: str) -> str:
    num = _dec(val, digits, lang)
    return f"%{num}" if lang == "tr" else f"{num}%"


def _spct(val: float, digits: int, lang: str) -> str:
    sgn = "+" if val > 0 else ("-" if val < 0 else "")
    num = _dec(abs(val), digits, lang)
    return f"{sgn}%{num}" if lang == "tr" else f"{sgn}{num}%"


def _tl_k(val: float, lang: str) -> str:
    return f"₺{_int_fmt(round(val / 1000.0), lang)}K"


def _tl_m(val: float, digits: int, lang: str) -> str:
    return f"₺{_dec(val / 1e6, digits, lang)}M"


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _svg_model_bars(sd: dict, lang: str) -> str:
    tr = lang == "tr"
    cmp = sd["model"]["comparison"]
    ovb = sd["model"]["overall_vs_baseline"]
    rows = [
        ("Seri + yıl ortancası" if tr else "Series + year median", cmp["baseline_series_year"]["mae"], cmp["baseline_series_year"]["mape"], "#a8a29e", False),
        ("Emsal ortancası (model+yıl)" if tr else "Comparable median", cmp["baseline_model_year"]["mae"], cmp["baseline_model_year"]["mape"], "#78716c", False),
        ("CatBoost (alternatif)" if tr else "CatBoost (benchmark)", cmp["catboost_svd"]["mae"], cmp["catboost_svd"]["mape"], "#2563eb", False),
        ("LightGBM (canlı model)" if tr else "LightGBM (served model)", cmp["lightgbm"]["mae"], cmp["lightgbm"]["mape"], "#059669", True),
    ]
    w, h = 560, 224
    label_x, bar_x, bar_max_w = 0, 198, 224
    max_val = max(r[1] for r in rows)
    row_h = 54
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">']
    for i, (lbl, mae, mape, color, bold) in enumerate(rows):
        y = 10 + i * row_h
        bw = (mae / max_val) * bar_max_w
        fw = "700" if bold else "500"
        fill_txt = "#18181b" if bold else "#44403c"
        parts.append(
            f'<text x="{label_x}" y="{y + 23}" font-family="{FONT}" font-size="14" font-weight="{fw}" fill="{fill_txt}">{_esc(lbl)}</text>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 4}" width="{bar_max_w}" height="28" rx="6" fill="#f3f2ed"/>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 4}" width="{bw:.1f}" height="28" rx="6" fill="{color}"/>'
        )
        if bold:
            badge = f"-{_pct(ovb['improvement_pct'], 0, lang)}"
            parts.append(
                f'<text x="{bar_x + bw - 9:.1f}" y="{y + 22.5}" text-anchor="end" font-family="{FONT}" font-size="13.5" font-weight="800" fill="#ffffff">{_esc(badge)}</text>'
            )
        val_txt = f"{_tl_k(mae, lang)} ({_pct(mape, 1, lang)})"
        parts.append(
            f'<text x="{bar_x + bar_max_w + 12}" y="{y + 23}" font-family="{FONT}" font-size="13.8" font-weight="{fw}" fill="{fill_txt}">{_esc(val_txt)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _svg_shap_full(sd: dict, lang: str) -> str:
    tr = lang == "tr"
    by_key = {g["key"]: g for g in sd["shap"]["groups"]}
    top_specs = [
        ("vehicle_age", "Araç yaşı" if tr else "Vehicle age", "#059669"),
        ("engine", "Motor (güç ve hacim)" if tr else "Engine (power & cc)", "#0d9488"),
        ("gb_mileage", "Kilometre" if tr else "Mileage", "#d97706"),
        ("model_series", "Model ve seri adı" if tr else "Model & series name", "#2563eb"),
        ("damage", "Hasar ve boya (13 alan)" if tr else "Damage & paint (13 cols)", "#dc2626"),
    ]
    used_share = sum(by_key[k]["share_pct"] for k, _, _ in top_specs)
    rest_share = max(0.0, 100.0 - used_share)

    rows = [
        (lbl, by_key[k]["share_pct"], by_key[k]["typical_pct"], col)
        for k, lbl, col in top_specs
    ] + [
        ("Segment, kasa, diğer" if tr else "Segment, body, other", rest_share, None, "#a8a29e")
    ]

    w, h = 1044, 344
    label_x, bar_x, bar_max_w = 0, 240, 520
    div_x = 804
    pill_cx = 924
    max_share = 46.0
    row_h = 50
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">']
    parts.append(
        f'<text x="{label_x}" y="22" font-family="{FONT}" font-size="13" font-weight="700" fill="#57534e">{"ÖZELLİK GRUBU" if tr else "FEATURE GROUP"}</text>'
    )
    parts.append(
        f'<text x="{bar_x}" y="22" font-family="{FONT}" font-size="13" font-weight="700" fill="#57534e">{"KARAR AĞIRLIĞI (SHAP PAYI)" if tr else "DECISION SHARE (SHAP)"}</text>'
    )
    parts.append(
        f'<text x="{pill_cx}" y="22" text-anchor="middle" font-family="{FONT}" font-size="13.5" font-weight="800" fill="#047857">{"TİPİK FİYAT ETKİSİ" if tr else "TYPICAL PRICE SHIFT"}</text>'
    )
    parts.append(f'<line x1="0" y1="33" x2="{w}" y2="33" stroke="#e4e2dd" stroke-width="1.2"/>')
    parts.append(f'<line x1="{div_x}" y1="6" x2="{div_x}" y2="{h - 6}" stroke="#e4e2dd" stroke-width="1.2"/>')

    for i, (lbl, share, typ, col) in enumerate(rows):
        y = 44 + i * row_h
        bw = (share / max_share) * bar_max_w
        bold = i == 0
        fw = "700" if bold else "600"
        parts.append(
            f'<text x="{label_x}" y="{y + 25}" font-family="{FONT}" font-size="15.5" font-weight="{fw}" fill="#18181b">{_esc(lbl)}</text>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 5}" width="{bar_max_w}" height="30" rx="7" fill="#f3f2ed"/>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 5}" width="{bw:.1f}" height="30" rx="7" fill="{col}" fill-opacity="0.92"/>'
        )
        share_s = _pct(share, 1, lang)
        if bw >= 86:
            parts.append(
                f'<text x="{bar_x + bw - 12:.1f}" y="{y + 25}" text-anchor="end" font-family="{FONT}" font-size="14.5" font-weight="800" fill="#ffffff">{_esc(share_s)}</text>'
            )
        else:
            parts.append(
                f'<text x="{bar_x + bw + 10:.1f}" y="{y + 25}" font-family="{FONT}" font-size="14.5" font-weight="700" fill="#292524">{_esc(share_s)}</text>'
            )
        if typ is not None:
            typ_s = f"±{_pct(typ, 1, lang)}"
            pill_w = 128
            pill_x = pill_cx - pill_w / 2
            if i == 0:
                p_fill, p_stroke, p_txt = "#ecfdf5", "#6ee7b7", "#047857"
            elif i == 1:
                p_fill, p_stroke, p_txt = "#f0fdfa", "#99f6e4", "#0f766e"
            else:
                p_fill, p_stroke, p_txt = "#f5f4ef", "#d6d3c9", "#18181b"
            parts.append(
                f'<rect x="{pill_x:.1f}" y="{y + 3}" width="{pill_w}" height="34" rx="17" fill="{p_fill}" stroke="{p_stroke}" stroke-width="1.3"/>'
            )
            parts.append(
                f'<text x="{pill_cx}" y="{y + 25.5}" text-anchor="middle" font-family="{FONT}" font-size="15.5" font-weight="800" fill="{p_txt}">{_esc(typ_s)}</text>'
            )
        else:
            parts.append(
                f'<text x="{pill_cx}" y="{y + 25}" text-anchor="middle" font-family="{FONT}" font-size="13.5" font-weight="600" fill="#78716c">{"marka ~%0" if tr else "brand ~0%"}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def _svg_coverage_large(sd: dict, lang: str) -> str:
    tr = lang == "tr"
    iv = sd["errors"]["interval"]
    cq = iv["coverage_by_quartile"]
    fwd = sd["errors"]["forward_test"]
    groups = [
        ("En ucuz" if tr else "Cheapest", cq["Q1"]["single_pct"], cq["Q1"]["scale_pct"]),
        ("Orta-alt" if tr else "Mid-low", cq["Q2"]["single_pct"], cq["Q2"]["scale_pct"]),
        ("Orta-üst" if tr else "Mid-high", cq["Q3"]["single_pct"], cq["Q3"]["scale_pct"]),
        ("En pahalı" if tr else "Costliest", cq["Q4"]["single_pct"], cq["Q4"]["scale_pct"]),
        ("Emsalsiz" if tr else "No match", iv["single"]["no_comparable_pct"], iv["scale"]["no_comparable_pct"]),
        ("Yeni veri" if tr else "Fresh ads", fwd["single_coverage_pct"], fwd["scale_coverage_pct"]),
    ]

    w, h = 580, 236
    pad_l, pad_r, pad_t, pad_b = 44, 12, 28, 38
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    ymin, ymax = 60.0, 100.0

    def y_of(v: float) -> float:
        return pad_t + ph * (1.0 - (v - ymin) / (ymax - ymin))

    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">']
    for tick in (60, 70, 80, 90, 100):
        yt = y_of(tick)
        col = "#18181b" if tick == 90 else "#e7e5e0"
        dash = ' stroke-dasharray="5 3.5"' if tick == 90 else ""
        sw = "1.7" if tick == 90 else "1"
        parts.append(f'<line x1="{pad_l}" y1="{yt:.1f}" x2="{w - pad_r}" y2="{yt:.1f}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        parts.append(
            f'<text x="{pad_l - 8}" y="{yt + 4.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="12" fill="#78716c">{f"%{tick}" if tr else f"{tick}%"}</text>'
        )

    slot = pw / len(groups)
    bw = 25
    for i, (lbl, s_val, sc_val) in enumerate(groups):
        cx = pad_l + i * slot + slot / 2
        x1 = cx - bw - 2.5
        x2 = cx + 2.5
        y1, y2 = y_of(s_val), y_of(sc_val)
        yb = y_of(ymin)
        parts.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bw}" height="{yb - y1:.1f}" rx="4" fill="#b8b5ad"/>')
        parts.append(f'<rect x="{x2:.1f}" y="{y2:.1f}" width="{bw}" height="{yb - y2:.1f}" rx="4" fill="#059669"/>')
        if i in (0, 4, 5):
            if i == 5:
                parts.append(
                    f'<text x="{x1 + bw / 2:.1f}" y="{y1 + 16:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="800" fill="#ffffff">{_dec(s_val, 0, lang)}</text>'
                )
                parts.append(
                    f'<text x="{x2 + bw / 2:.1f}" y="{y2 + 16:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="800" fill="#ffffff">{_dec(sc_val, 1, lang)}</text>'
                )
            else:
                parts.append(
                    f'<text x="{x1 + bw / 2:.1f}" y="{y1 - 5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="700" fill="#57534e" paint-order="stroke" stroke="#ffffff" stroke-width="4">{_dec(s_val, 0, lang)}</text>'
                )
                parts.append(
                    f'<text x="{x2 + bw / 2:.1f}" y="{y2 - 6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12.2" font-weight="800" fill="#047857" paint-order="stroke" stroke="#ffffff" stroke-width="4">{_dec(sc_val, 1, lang)}</text>'
                )
        parts.append(
            f'<text x="{cx:.1f}" y="{h - 14}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#44403c">{_esc(lbl)}</text>'
        )

    parts.append('<rect x="200" y="3" width="12" height="12" rx="3" fill="#b8b5ad"/>')
    parts.append(f'<text x="217" y="13" font-family="{FONT}" font-size="12.2" fill="#57534e">{"Sabit bant (eski)" if tr else "Fixed band (old)"}</text>')
    parts.append('<rect x="336" y="3" width="12" height="12" rx="3" fill="#059669"/>')
    parts.append(f'<text x="353" y="13" font-family="{FONT}" font-size="12.2" font-weight="700" fill="#18181b">{"Araca özel (yeni)" if tr else "Adaptive (new)"}</text>')
    parts.append('<line x1="478" y1="9" x2="498" y2="9" stroke="#18181b" stroke-width="1.8" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="504" y="13" font-family="{FONT}" font-size="12" font-weight="700" fill="#18181b">{"Hedef %90" if tr else "Goal 90%"}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_reliability_large(sd: dict, lang: str) -> str:
    tr = lang == "tr"
    by_shown = [r for r in sd["errors"]["interval"]["hit_probability"]["by_shown"] if r["shown"] >= 3]
    w, h = 470, 198
    pad_l, pad_r, pad_t, pad_b = 40, 12, 20, 34
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    def y_of(v: float) -> float:
        return pad_t + ph * (1.0 - v / 100.0)

    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">']
    for tick in (0, 25, 50, 75, 100):
        yt = y_of(tick)
        parts.append(f'<line x1="{pad_l}" y1="{yt:.1f}" x2="{w - pad_r}" y2="{yt:.1f}" stroke="#e7e5e0" stroke-width="1"/>')
        if tick in (0, 50, 100):
            parts.append(
                f'<text x="{pad_l - 7}" y="{yt + 4.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.8" fill="#78716c">{f"%{tick}" if tr else f"{tick}%"}</text>'
            )

    slot = pw / len(by_shown)
    bw = 34
    pts = []
    for i, r in enumerate(by_shown):
        cx = pad_l + i * slot + slot / 2
        val = float(r["observed_pct"])
        yb = y_of(0)
        yt = y_of(val)
        col = "#059669" if r["shown"] >= 8 else ("#0d9488" if r["shown"] >= 6 else "#d97706")
        parts.append(f'<rect x="{cx - bw / 2:.1f}" y="{yt:.1f}" width="{bw}" height="{yb - yt:.1f}" rx="5" fill="{col}" fill-opacity="0.9"/>')
        parts.append(
            f'<text x="{cx:.1f}" y="{yt - 6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12.2" font-weight="800" fill="#18181b">{_pct(val, 0, lang)}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{h - 12}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="700" fill="#44403c">{r["shown"]}/10</text>'
        )
        exp_val = min(95.0, r["shown"] * 10.0 + 5.0)
        pts.append(f"{cx:.1f},{y_of(exp_val):.1f}")

    parts.append(
        f'<polyline points="{" ".join(pts)}" fill="none" stroke="#18181b" stroke-width="1.8" stroke-dasharray="4.5 3.5" opacity="0.55"/>'
    )
    parts.append("</svg>")
    return "".join(parts)


def _slide_footer(lang: str, idx: int, total: int = 3) -> str:
    tr = lang == "tr"
    left = (
        "Sadık Çoban | İkinci El Araç Fiyat Tahmini ve Güven Aralığı Sistemi"
        if tr else
        "Sadık Çoban | Used Car Price Prediction & Confidence Range System"
    )
    right = "sadikcoban.com/projects/car-price | github.com/sadik-coban/car-price-prediction-pipeline"
    return (
        f'<footer class="footer"><span>{_esc(left)}</span>'
        f'<span class="f-right">{_esc(right)}</span></footer>'
    )


def render_deck_html(sd: dict, lang: str) -> str:
    tr = lang == "tr"
    ov = sd["overview"]
    ovb = sd["model"]["overall_vs_baseline"]
    smb = sd["model"]["same_listing_vs_baseline"]
    lgb = sd["model"]["comparison"]["lightgbm"]
    base = sd["model"]["comparison"]["baseline_model_year"]
    hed_terms = sd["drivers"]["hedonic"]["terms"]
    er = sd["errors"]["summary"]
    iv = sd["errors"]["interval"]
    hit = iv["hit_probability"]
    fwd = sd["errors"]["forward_test"]
    qs = {r["quarter"]: r for r in sd["errors"]["by_quartile"]}
    by_s = {r["shown"]: r for r in hit["by_shown"]}
    corr_ak = sd["shap"]["model_comparison"]["corr_age_mileage"]

    # ---------- SLIDE 1 ----------
    s1_title = (
        "İkinci El Araç Fiyat Tahmini ve Güven Aralığı Sistemi"
        if tr else
        "Used Car Price Prediction & Confidence Range System"
    )
    s1_sub = (
        f"Ocak - Haziran 2026 ({ov['n_snapshots']} canlı tarama) | {_int_fmt(ov['n_listings'], lang)} tekil BMW ve Audi ilanı | Ortanca {_tl_m(ov['price']['median'], 2, lang)}"
        if tr else
        f"Jan - Jun 2026 ({ov['n_snapshots']} live scrapes) | {_int_fmt(ov['n_listings'], lang)} unique BMW & Audi listings | Median {_tl_m(ov['price']['median'], 2, lang)}"
    )
    kpis = [
        (
            "ORTALAMA TAHMİN HATASI" if tr else "AVERAGE PREDICTION ERROR",
            f"{_tl_k(lgb['mae'], lang)} ({_pct(lgb['mape'], 1, lang)})",
            (f"Tipik hata {_pct(er['abs_resid_median_pct'], 1, lang)}, fiyat farklarının {_pct(lgb['r2'] * 100, 1, lang)}'ünü açıklar (R²)"
             if tr else
             f"Typical error {_pct(er['abs_resid_median_pct'], 1, lang)}, explains {_pct(lgb['r2'] * 100, 1, lang)} of variance (R²)"),
            True,
        ),
        (
            "EMSAL ORTANCASINA FARK" if tr else "GAIN VS COMPARABLE MEDIAN",
            f"-{_pct(ovb['improvement_pct'], 1, lang)} " + ("hata" if tr else "error"),
            (f"Araç başı ~{_tl_k(ovb['gap_tl'], lang)} kazanç ({_tl_k(base['mae'], lang)} → {_tl_k(lgb['mae'], lang)})"
             if tr else
             f"~{_tl_k(ovb['gap_tl'], lang)} closer/car ({_tl_k(base['mae'], lang)} → {_tl_k(lgb['mae'], lang)})"),
            False,
        ),
        (
            "ARACA ÖZEL FİYAT BANDI" if tr else "ADAPTIVE 90% PRICE BAND",
            f"{_pct(iv['scale']['coverage_pct'], 1, lang)} " + ("bant isabeti" if tr else "inside band"),
            (f"Her fiyat grubunda ~%90, {_pct(iv['scale']['narrower_than_single_pct'], 1, lang)} ilanda daha dar"
             if tr else
             f"~90% across all tiers, tighter on {_pct(iv['scale']['narrower_than_single_pct'], 1, lang)} of ads"),
            False,
        ),
        (
            "EN YÜKSEK GÜVEN PUANI" if tr else "TOP CONFIDENCE SCORE",
            f"9/10 → {_pct(by_s[9]['observed_pct'], 1, lang)}",
            (f"9/10 puan alan araçların {_pct(by_s[9]['observed_pct'], 1, lang)}'si ±%10 içinde"
             if tr else
             f"{_pct(by_s[9]['observed_pct'], 1, lang)} of 9/10 cars land within ±10%"),
            False,
        ),
    ]
    kpi_html = "".join(
        f'<div class="kpi{" kpi-primary" if prim else ""}"><div class="kpi-lbl">{_esc(lbl)}</div>'
        f'<div class="kpi-val">{_esc(val)}</div><div class="kpi-sub">{_esc(sub)}</div></div>'
        for lbl, val, sub, prim in kpis
    )

    pipe_steps = [
        ("01", "Veri Toplama" if tr else "Data Collection", f"{_int_fmt(ov['n_raw'], lang)} " + ("kayıt (4 canlı tarama, TR plaka)" if tr else "records (4 live scrapes, TR plates)"), "neutral"),
        ("02", "Veri Temizliği" if tr else "Data Cleaning", f"{_int_fmt(ov['n_listings'], lang)} " + (f"tekil ilan, {ov['n_features']} öznitelik" if tr else f"unique listings, {ov['n_features']} features"), "neutral"),
        ("03", "Fiyat Modeli" if tr else "Price Model", "LightGBM + model adı kodlama (5 katlı çapraz test)" if tr else "LightGBM + model-name encoding (5-fold CV)", "green"),
        ("04", "Güven Katmanı" if tr else "Uncertainty Layer", "%90 araca özel fiyat bandı + 10'da N güven puanı" if tr else "90% adaptive price band + N/10 confidence score", "green"),
        ("05", "Açıklama & Sınama" if tr else "Explain & Validate", f"SHAP fiyat ayrıştırması + {_int_fmt(fwd['test_n'], lang)} yeni ilanda zaman testi" if tr else f"Exact SHAP attribution + {_int_fmt(fwd['test_n'], lang)} fresh-listing test", "amber"),
    ]
    pipe_html = "".join(
        f'<div class="pstep pstep-{tone}"><span class="pnum">{num}</span><div><div class="ptitle">{_esc(t)}</div><div class="pdesc">{_esc(d)}</div></div></div>'
        for num, t, d, tone in pipe_steps
    )

    model_note = (
        f"<strong>100 araçlık stokta ~{_tl_m(ovb['gap_100_cars_m'] * 1e6, 1, lang)}</strong> daha az toplam hata. "
        f"Aynı model ve yıldan emsali olan ilanlarda ({_pct(smb['share_pct'], 1, lang)}) bile model "
        f"<strong>{_pct(smb['improvement_pct'], 1, lang)} daha isabetli</strong> ({_tl_k(smb['baseline_mae'], lang)} → {_tl_k(smb['model_mae'], lang)})."
        if tr else
        f"<strong>~{_tl_m(ovb['gap_100_cars_m'] * 1e6, 1, lang)} lower total error</strong> per 100-car inventory. "
        f"Even where exact model+year comparables exist ({_pct(smb['share_pct'], 1, lang)}), LightGBM cuts error by "
        f"<strong>{_pct(smb['improvement_pct'], 1, lang)}</strong> ({_tl_k(smb['baseline_mae'], lang)} → {_tl_k(smb['model_mae'], lang)})."
    )

    # ---------- SLIDE 2 ----------
    s2_title = "Fiyatı En Çok Ne Belirliyor?" if tr else "What Drives Asking Prices Most?"
    s2_sub = (
        "Modelin her özellik grubuna verdiği karar ağırlığı (SHAP) ve bir aracın fiyatını tipik oynatma oranı"
        if tr else
        "Each feature group's share in model decisions (SHAP) and typical asking-price shift per car"
    )
    hed_tiles = [
        ("Kilometre (+100 bin km)" if tr else "Mileage (+100k km)", _spct(hed_terms["km100k"]["model_control"]["pct"], 1, lang)),
        ("Ağır hasar kaydı" if tr else "Heavy damage record", _spct(hed_terms["heavy_damage"]["model_control"]["pct"], 1, lang)),
        ("Araç yaşı (+1 yıl)" if tr else "Vehicle age (+1 year)", _spct(hed_terms["age"]["model_control"]["pct"], 1, lang)),
        ("Değişen parça (her biri)" if tr else "Replaced panel (each)", _spct(hed_terms["changed"]["model_control"]["pct"], 1, lang)),
        ("Boyalı parça (her biri)" if tr else "Painted panel (each)", _spct(hed_terms["painted"]["model_control"]["pct"], 1, lang)),
    ]
    hed_html = "".join(
        f'<div class="htile"><div class="hval">{_esc(v)}</div><div class="hlbl">{_esc(k)}</div></div>'
        for k, v in hed_tiles
    )
    hed_heading = (
        f"Aynı Araç Modelinde Ortalama Fiyat Farkı ({_int_fmt(sd['drivers']['hedonic']['n'], lang)} ilan)"
        if tr else
        f"Average Same-Model Price Impact ({_int_fmt(sd['drivers']['hedonic']['n'], lang)} listings)"
    )
    hed_foot = (
        f"Diğer özellikler sabit tutularak ölçülen kontrollü farklar. LightGBM ve CatBoost yaş ile km payını farklı dağıtsa da toplam yaş+km etkisinde <strong>{_dec(corr_ak, 3, lang)}</strong> uyumludur."
        if tr else
        f"Controlled associations holding other recorded specs fixed. LightGBM and CatBoost split age/mileage differently yet align at <strong>{_dec(corr_ak, 3, lang)}</strong> on their combined impact."
    )

    # ---------- SLIDE 3 ----------
    s3_title = (
        "Güven Bandı, Zaman Testi ve İş Kararı"
        if tr else
        "Adaptive Price Band, Time Test & Business Playbook"
    )
    s3_sub = (
        "Tek fiyat yerine araca özel %90 fiyat bandı, güven puanı ve hiç görmediği yeni ilanlarda doğrulama"
        if tr else
        "Vehicle-adaptive 90% confidence intervals, hit probability scores, and validation on fresh listings"
    )
    cov_note = (
        f"Sabit bant ucuzda <strong>{_pct(iv['coverage_by_quartile']['Q1']['single_pct'], 1, lang)}</strong>, emsalsizde <strong>{_pct(iv['single']['no_comparable_pct'], 1, lang)}</strong> seviyesine düşer. "
        f"Araca özel bant <strong>{_pct(iv['scale']['narrower_than_single_pct'], 1, lang)}</strong> ilanda daha dar kalarak her fiyat grubunda ~%90'ı korur."
        if tr else
        f"Fixed margins drop to <strong>{_pct(iv['coverage_by_quartile']['Q1']['single_pct'], 1, lang)}</strong> on cheap cars and <strong>{_pct(iv['single']['no_comparable_pct'], 1, lang)}</strong> on zero-comparable cars. "
        f"Adaptive bands are narrower on <strong>{_pct(iv['scale']['narrower_than_single_pct'], 1, lang)}</strong> of cars while holding ~90% across price tiers."
    )
    fwd_title = (
        f"Yeni Zaman Testi ({_int_fmt(fwd['train_n'], lang)} eski → {_int_fmt(fwd['test_n'], lang)} yeni ilan, {fwd['test_snap']})"
        if tr else
        f"Fresh Time Test ({_int_fmt(fwd['train_n'], lang)} earlier → {_int_fmt(fwd['test_n'], lang)} fresh ads, {fwd['test_snap']})"
    )
    fwd_body = (
        f"Hata: <strong>{_pct(fwd['oof_same_mape'], 2, lang)} → {_pct(fwd['mape'], 2, lang)}</strong> (+{_dec(fwd['mape_difference'], 2, lang)} puan) | "
        f"Bant: <strong>{_pct(fwd['scale_coverage_pct'], 1, lang)}</strong> (hedef %90, emsalsizde <strong>{_pct(fwd['scale_no_comparable_coverage_pct'], 1, lang)}</strong>) | "
        f"±%10 içinde: <strong>{_pct(fwd['hit_mean_observed_pct'], 1, lang)}</strong>"
        if tr else
        f"Error: <strong>{_pct(fwd['oof_same_mape'], 2, lang)} → {_pct(fwd['mape'], 2, lang)}</strong> (+{_dec(fwd['mape_difference'], 2, lang)} pts) | "
        f"Band: <strong>{_pct(fwd['scale_coverage_pct'], 1, lang)}</strong> (90% goal, no match <strong>{_pct(fwd['scale_no_comparable_coverage_pct'], 1, lang)}</strong>) | "
        f"Within ±10%: <strong>{_pct(fwd['hit_mean_observed_pct'], 1, lang)}</strong>"
    )

    play_items = (
        [
            ("ok", "<strong>Birincil referans:</strong> 20+ emsalli BMW/Audi ilanları ve <code>8/10</code> veya <code>9/10</code> güven puanlı araçlar."),
            ("warn", f"<strong>Uzman onayına düşür:</strong> En ucuz %25 (&lt; {_tl_m(ov['price']['p25'], 2, lang)}), 18+ yaş, F/S üst/spor sınıf, emsalsiz veya <code>5/10</code> ve altı."),
            ("info", f"<strong>TL riski pahalıda:</strong> En pahalı %25'te yüzde hata en düşük ({_pct(qs['Q4']['median_abs_pct'], 1, lang)}) ama toplam TL hatasının <strong>{_pct(qs['Q4']['tl_share_pct'], 1, lang)}</strong>'u burada."),
        ]
        if tr else
        [
            ("ok", "<strong>Primary reference:</strong> Well-covered BMW & Audi cars (20+ comparables) and listings scoring <code>8/10</code> or <code>9/10</code>."),
            ("warn", f"<strong>Route to specialist:</strong> Cheapest 25% (&lt; {_tl_m(ov['price']['p25'], 2, lang)}), 18+ yrs, luxury/sports (F/S), no match, or <code>≤ 5/10</code>."),
            ("info", f"<strong>Currency risk at top:</strong> Costliest 25% has the lowest % error ({_pct(qs['Q4']['median_abs_pct'], 1, lang)}) yet carries <strong>{_pct(qs['Q4']['tl_share_pct'], 1, lang)}</strong> of total lira error."),
        ]
    )
    eng_items = (
        [
            ("ok", "<strong>Uçtan uca canlı sistem:</strong> Otomatik veri temizliği, iki dilli etkileşimli web raporları ve canlı fiyat tahmin arayüzü."),
            ("ok", "<strong>Model doğrulaması:</strong> CatBoost ile aynı doğrulukta çalışan LightGBM seçildi; marka adı ablasyonu ek sinyal olmadığını doğruladı."),
            ("info", "<strong>Açıklanabilir yapı:</strong> Her tahmin SHAP ile ayrıştırılır ve yeni taramalar geldikçe performans izlenebilir."),
        ]
        if tr else
        [
            ("ok", "<strong>End-to-end live system:</strong> Automated data pipeline, bilingual interactive web reports, and a live price predictor UI."),
            ("ok", "<strong>Model validation:</strong> LightGBM matched CatBoost accuracy in a simpler pipeline; ablation confirmed brand adds virtually zero gain."),
            ("info", "<strong>Explainable design:</strong> Every estimate is decomposed via SHAP and can be tracked on fresh snapshots over time."),
        ]
    )

    def render_bullets(items: list[tuple[str, str]]) -> str:
        return '<ul class="bullets">' + "".join(
            f'<li class="b-{k}"><span class="dot"></span><div>{b}</div></li>' for k, b in items
        ) + "</ul>"

    rendered = f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{_esc(s1_title)}</title>
<style>
  :root {{
    --paper: #fdfcf9;
    --card: #ffffff;
    --subtle: #f5f4ef;
    --ink: #18181b;
    --muted: #57534e;
    --line: #e4e2dd;
    --green: #059669;
    --green-dark: #047857;
    --green-soft: #ecfdf5;
    --amber: #d97706;
    --amber-soft: #fffbeb;
    --blue: #2563eb;
    --sans: 'Segoe UI Variable', 'Segoe UI', 'Inter', system-ui, -apple-system, sans-serif;
  }}
  @page {{
    size: 1200px 900px;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}
  html, body {{
    background: #dcdad3;
    color: var(--ink);
    font-family: var(--sans);
    font-variant-numeric: tabular-nums;
    line-height: 1.38;
  }}
  .slide {{
    width: 1200px;
    height: 900px;
    margin: 20px auto;
    padding: 36px 44px 28px;
    background: var(--paper);
    box-shadow: 0 14px 40px rgba(24, 24, 27, 0.16);
    display: flex;
    flex-direction: column;
    gap: 20px;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
  }}
  .slide:last-of-type {{
    page-break-after: auto;
    break-after: auto;
  }}
  @media print {{
    html, body {{ background: var(--paper); }}
    .slide {{ margin: 0; box-shadow: none; }}
  }}
  body.single-mode {{ background: var(--paper); }}
  body.single-mode .slide {{ display: none; margin: 0; box-shadow: none; }}
  body.single-mode .slide.active {{ display: flex; }}

  /* Header */
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    padding-bottom: 16px;
    border-bottom: 3px solid var(--green);
  }}
  h1 {{
    font-size: 31px;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.15;
    color: var(--ink);
  }}
  .subtitle {{
    margin-top: 6px;
    font-size: 15px;
    color: var(--muted);
  }}
  .slide-badge {{
    flex-shrink: 0;
    font-size: 14px;
    font-weight: 800;
    color: var(--green-dark);
    background: var(--green-soft);
    border: 1.5px solid #6ee7b7;
    border-radius: 999px;
    padding: 7px 16px;
  }}

  /* KPI Row */
  .kpis {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
  }}
  .kpi {{
    background: var(--card);
    border: 1.2px solid var(--line);
    border-radius: 14px;
    padding: 16px 18px;
  }}
  .kpi-primary {{
    background: linear-gradient(135deg, #ecfdf5 0%, #ffffff 78%);
    border-color: #6ee7b7;
  }}
  .kpi-lbl {{
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: var(--muted);
    margin-bottom: 6px;
  }}
  .kpi-primary .kpi-lbl {{ color: var(--green-dark); }}
  .kpi-val {{
    font-size: 26px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--ink);
  }}
  .kpi-primary .kpi-val {{ color: var(--green-dark); }}
  .kpi-sub {{
    margin-top: 6px;
    font-size: 12.8px;
    color: var(--muted);
    line-height: 1.35;
  }}

  /* Grids & Cards */
  .grid-s1 {{
    display: grid;
    grid-template-columns: 0.86fr 1.14fr;
    gap: 18px;
    flex: 1;
  }}
  .grid-s3-top {{
    display: grid;
    grid-template-columns: 1.14fr 0.86fr;
    gap: 18px;
  }}
  .grid-s3-bot {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
    flex: 1;
  }}
  .card {{
    background: var(--card);
    border: 1.2px solid var(--line);
    border-radius: 14px;
    padding: 18px 22px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    gap: 14px;
  }}
  .card h2 {{
    font-size: 18.5px;
    font-weight: 800;
    letter-spacing: -0.015em;
    color: var(--ink);
  }}
  .card .csub {{
    font-size: 13.2px;
    color: var(--muted);
    margin-top: 2px;
  }}
  .note {{
    margin-top: auto;
    font-size: 13.4px;
    color: #44403c;
    background: var(--subtle);
    border-radius: 9px;
    padding: 11px 14px;
    line-height: 1.44;
  }}
  .note strong {{ color: var(--ink); }}

  /* Pipeline vertical list on Slide 1 */
  .plist {{
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    flex: 1;
    gap: 10px;
    margin-top: 2px;
  }}
  .pstep {{
    display: flex;
    align-items: center;
    gap: 13px;
    border-radius: 10px;
    padding: 12px 14px;
    border: 1px solid var(--line);
    background: var(--subtle);
  }}
  .pstep-green {{ background: var(--green-soft); border-color: #a7f3d0; }}
  .pstep-amber {{ background: var(--amber-soft); border-color: #fde68a; }}
  .pnum {{
    font-size: 13px;
    font-weight: 800;
    width: 30px;
    height: 30px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #ffffff;
    border: 1px solid var(--line);
    color: var(--ink);
    flex-shrink: 0;
  }}
  .pstep-green .pnum {{ color: var(--green-dark); border-color: #6ee7b7; }}
  .pstep-amber .pnum {{ color: #b45309; border-color: #fcd34d; }}
  .ptitle {{ font-size: 14px; font-weight: 700; color: var(--ink); }}
  .pdesc {{ font-size: 12.6px; color: var(--muted); }}

  /* Hedonic 5-tile strip on Slide 2 */
  .hed-card {{
    background: var(--card);
    border: 1.2px solid var(--line);
    border-radius: 14px;
    padding: 18px 22px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .hed-grid {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 12px;
  }}
  .htile {{
    background: var(--subtle);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 12px 14px;
    text-align: center;
  }}
  .hval {{
    font-size: 23px;
    font-weight: 800;
    color: var(--green-dark);
    letter-spacing: -0.02em;
  }}
  .hlbl {{
    margin-top: 4px;
    font-size: 12.6px;
    font-weight: 600;
    color: #44403c;
  }}
  .hfoot {{
    font-size: 13px;
    color: var(--muted);
  }}
  .hfoot strong {{ color: var(--ink); }}

  /* Forward test callout on Slide 3 */
  .fwd-box {{
    margin-top: auto;
    background: var(--amber-soft);
    border: 1.3px solid #fcd34d;
    border-radius: 10px;
    padding: 11px 14px;
    font-size: 13px;
    color: #44403c;
    line-height: 1.45;
  }}
  .fwd-title {{
    font-size: 12.6px;
    font-weight: 800;
    color: #b45309;
    margin-bottom: 3px;
  }}
  .fwd-box strong {{ color: var(--ink); }}

  /* Bullets on Slide 3 */
  .bullets {{
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .bullets li {{
    display: flex;
    align-items: flex-start;
    gap: 10px;
    font-size: 13.4px;
    color: #3f3f46;
    line-height: 1.42;
  }}
  .bullets strong {{ color: var(--ink); }}
  .bullets code {{
    font-family: var(--sans);
    font-size: 12.5px;
    font-weight: 700;
    background: var(--subtle);
    border: 1px solid var(--line);
    border-radius: 5px;
    padding: 0 5px;
    color: var(--ink);
  }}
  .dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-top: 6px;
    flex-shrink: 0;
  }}
  .b-ok .dot {{ background: var(--green); }}
  .b-warn .dot {{ background: var(--amber); }}
  .b-info .dot {{ background: var(--blue); }}

  /* Footer */
  .footer {{
    margin-top: auto;
    padding-top: 10px;
    border-top: 1px solid var(--line);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12.2px;
    color: var(--muted);
  }}
  .f-right {{ font-weight: 600; color: #44403c; }}
</style>
</head>
<body>
  <!-- SLIDE 1 -->
  <section class="slide" data-slide="1">
    <header class="header">
      <div>
        <h1>{_esc(s1_title)}</h1>
        <p class="subtitle">{_esc(s1_sub)}</p>
      </div>
      <div class="slide-badge">1 / 3</div>
    </header>

    <div class="kpis">{kpi_html}</div>

    <div class="grid-s1">
      <article class="card">
        <div>
          <h2>{_esc("Sistem Nasıl Çalışıyor?" if tr else "How the System Works")}</h2>
          <p class="csub">{_esc("Ham ilandan fiyat bandı ve açıklamaya 5 adım" if tr else "5 stages from raw scrape to price band & explanation")}</p>
        </div>
        <div class="plist">{pipe_html}</div>
      </article>

      <article class="card">
        <div>
          <h2>{_esc("Model, Emsal Ortancasından Ne Kadar İyi?" if tr else "How Much Does ML Beat Comparable Median?")}</h2>
          <p class="csub">{_esc("Daha önce görmediği ilanlarda ortalama TL ve yüzde hatası" if tr else "Average currency and percentage error on unseen listings")}</p>
        </div>
        {_svg_model_bars(sd, lang)}
        <div class="note">{model_note}</div>
      </article>
    </div>

    {_slide_footer(lang, 1)}
  </section>

  <!-- SLIDE 2 -->
  <section class="slide" data-slide="2">
    <header class="header">
      <div>
        <h1>{_esc(s2_title)}</h1>
        <p class="subtitle">{_esc(s2_sub)}</p>
      </div>
      <div class="slide-badge">2 / 3</div>
    </header>

    <article class="card" style="padding: 20px 26px;">
      {_svg_shap_full(sd, lang)}
    </article>

    <article class="hed-card">
      <div>
        <h2>{_esc(hed_heading)}</h2>
      </div>
      <div class="hed-grid">{hed_html}</div>
      <div class="hfoot">{hed_foot}</div>
    </article>

    {_slide_footer(lang, 2)}
  </section>

  <!-- SLIDE 3 -->
  <section class="slide" data-slide="3">
    <header class="header">
      <div>
        <h1>{_esc(s3_title)}</h1>
        <p class="subtitle">{_esc(s3_sub)}</p>
      </div>
      <div class="slide-badge">3 / 3</div>
    </header>

    <div class="grid-s3-top">
      <article class="card">
        <div>
          <h2>{_esc("Sabit Bant vs Araca Özel Bant (%90 Hedef)" if tr else "Fixed Band vs Adaptive Band (90% Goal)")}</h2>
          <p class="csub">{_esc("Gerçek fiyatın verilen bandın içinde kalma oranı" if tr else "Share of actual prices staying inside the predicted band")}</p>
        </div>
        {_svg_coverage_large(sd, lang)}
        <div class="note">{cov_note}</div>
      </article>

      <article class="card">
        <div>
          <h2>{_esc('Model Ne Zaman Emin? ("10\'da N")' if tr else 'When to Trust It ("N of 10" Score)')}</h2>
          <p class="csub">{_esc("Güven puanına göre ±%10 içinde tutma oranı" if tr else "Observed share landing within ±10% by score")}</p>
        </div>
        {_svg_reliability_large(sd, lang)}
        <div class="fwd-box">
          <div class="fwd-title">{_esc(fwd_title)}</div>
          <div>{fwd_body}</div>
        </div>
      </article>
    </div>

    <div class="grid-s3-bot">
      <article class="card">
        <h2>{_esc("İş Kararı: Ne Zaman Otomatik, Ne Zaman Uzman?" if tr else "Business Playbook: Automate vs Human Review")}</h2>
        {render_bullets(play_items)}
      </article>

      <article class="card">
        <h2>{_esc("Mühendislik ve Sistem Tasarımı" if tr else "Engineering & System Design")}</h2>
        {render_bullets(eng_items)}
      </article>
    </div>

    {_slide_footer(lang, 3)}
  </section>

  <script>
    const p = new URLSearchParams(location.search);
    const s = p.get('slide');
    if (s) {{
      document.body.classList.add('single-mode');
      const el = document.querySelector(`.slide[data-slide="${{s}}"]`);
      if (el) el.classList.add('active');
    }}
  </script>
</body>
</html>
"""
    for forbidden in ("·", "—", "–"):
        assert forbidden not in rendered, f"Forbidden punctuation {forbidden!r} found in {lang} slides"
    return rendered


def _find_browser() -> Path | None:
    for p in EDGE_CANDIDATES:
        if p.exists():
            return p
    for name in ("msedge", "chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def _export_deck(html_path: Path, lang: str, browser: Path) -> None:
    uri = html_path.resolve().as_uri()
    pdf_path = html_path.with_suffix(".pdf")
    common = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        "--run-all-compositor-stages-before-draw",
    ]
    subprocess.run(
        common + [f"--print-to-pdf={pdf_path}", "--no-pdf-header-footer", uri],
        check=True,
        capture_output=True,
    )
    for slide_idx in (1, 2, 3):
        png_path = html_path.parent / f"slide-{slide_idx}.{lang}.png"
        subprocess.run(
            common
            + [
                "--window-size=1200,900",
                "--force-device-scale-factor=2",
                f"--screenshot={png_path}",
                f"{uri}?slide={slide_idx}",
            ],
            check=True,
            capture_output=True,
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build 3-slide 4:3 LinkedIn deck from site_data.json")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--export", action="store_true", help="Export 3-page PDF and 2x PNG slides")
    args = ap.parse_args(argv)

    sd = json.loads(args.data.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    browser = _find_browser() if args.export else None
    if args.export and browser is None:
        print("Warning: no Edge/Chrome executable found; skipping PDF/PNG export.", file=sys.stderr)

    for lang in ("tr", "en"):
        out_html = args.out / f"slides.{lang}.html"
        out_html.write_text(render_deck_html(sd, lang), encoding="utf-8")
        print(f"Wrote {out_html}")
        if browser is not None:
            _export_deck(out_html, lang, browser)
            print(f"Exported {out_html.with_suffix('.pdf')} and slide-1..3.{lang}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
