"""
Build bilingual (TR/EN) single-page A4 infographic posters (HTML + inline SVG)
directly from reports/site_data.json, designed for instant first-glance clarity
for HR, hiring managers, business stakeholders, and technical reviewers alike.

Usage:
    python tools/build_infographic.py
    python tools/build_infographic.py --export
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


def _svg_pipeline(sd: dict, lang: str) -> str:
    tr = lang == "tr"
    ov = sd["overview"]
    fwd = sd["errors"]["forward_test"]
    steps = [
        (
            "01",
            "Veri Toplama" if tr else "Data Collection",
            f"{_int_fmt(ov['n_raw'], lang)} " + ("kayıt" if tr else "records"),
            f"{ov['n_snapshots']} " + ("canlı tarama, TR plaka" if tr else "live scrapes, TR plates"),
            "#f3f2ed",
            "#d6d3c9",
            "#57534e",
        ),
        (
            "02",
            "Temizlik" if tr else "Cleaning",
            f"{_int_fmt(ov['n_listings'], lang)} " + ("ilan" if tr else "listings"),
            f"{ov['n_features']} " + ("özellik, tekil ilanlar" if tr else "features, unique listings"),
            "#f3f2ed",
            "#d6d3c9",
            "#57534e",
        ),
        (
            "03",
            "Fiyat Modeli" if tr else "Price Model",
            "LightGBM",
            "Fiyat tahmini (5 katlı test)" if tr else "Price estimate (5-fold CV)",
            "#ecfdf5",
            "#6ee7b7",
            "#047857",
        ),
        (
            "04",
            "Güven Bandı" if tr else "Price Range",
            "%90 " + ("Fiyat Bandı" if tr else "Range") if tr else "90% Range",
            "Alt/üst fiyat + 10'da N puan" if tr else "Min/max price + N/10 score",
            "#ecfdf5",
            "#6ee7b7",
            "#047857",
        ),
        (
            "05",
            "Açıklama & Test" if tr else "Explain & Test",
            "SHAP + Yeni Veri" if tr else "SHAP + Fresh",
            f"{_int_fmt(fwd['test_n'], lang)} " + ("yeni ilanda sınama" if tr else "fresh-listing test"),
            "#fffbeb",
            "#fcd34d",
            "#b45309",
        ),
    ]

    FONT = "Segoe UI Variable, Segoe UI, Inter, system-ui, sans-serif"
    w, h = 738, 66
    box_w, gap, box_h = 134, 17, 62
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg" role="img">'
    ]
    for i, (num, title, stat, sub, fill, stroke, accent) in enumerate(steps):
        x = i * (box_w + gap)
        y = 2
        parts.append(
            f'<rect x="{x}" y="{y}" width="{box_w}" height="{box_h}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x + 9}" y="{y + 15}" font-family="{FONT}" font-size="8.5" font-weight="700" fill="{accent}">{num}</text>'
        )
        parts.append(
            f'<text x="{x + 25}" y="{y + 15}" font-family="{FONT}" font-size="9.4" font-weight="700" fill="#18181b">{_esc(title)}</text>'
        )
        parts.append(
            f'<text x="{x + 9}" y="{y + 34}" font-family="{FONT}" font-size="11.4" font-weight="700" fill="#18181b">{_esc(stat)}</text>'
        )
        parts.append(
            f'<text x="{x + 9}" y="{y + 50}" font-family="{FONT}" font-size="7.9" fill="#57534e">{_esc(sub)}</text>'
        )
        if i < len(steps) - 1:
            ax1 = x + box_w + 3
            ax2 = x + box_w + gap - 4
            ay = y + box_h / 2
            parts.append(
                f'<line x1="{ax1}" y1="{ay}" x2="{ax2 - 3}" y2="{ay}" stroke="#a8a29e" stroke-width="1.4"/>'
            )
            parts.append(
                f'<polygon points="{ax2},{ay} {ax2 - 5},{ay - 3.2} {ax2 - 5},{ay + 3.2}" fill="#a8a29e"/>'
            )
    parts.append("</svg>")
    return "".join(parts)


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
    FONT = "Segoe UI Variable, Segoe UI, Inter, system-ui, sans-serif"
    w, h = 326, 152
    label_x, bar_x, bar_max_w = 0, 126, 120
    max_val = max(r[1] for r in rows)
    row_h = 35
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">']
    for i, (lbl, mae, mape, color, bold) in enumerate(rows):
        y = 8 + i * row_h
        bw = (mae / max_val) * bar_max_w
        fw = "700" if bold else "500"
        fill_txt = "#18181b" if bold else "#44403c"
        parts.append(
            f'<text x="{label_x}" y="{y + 15}" font-family="{FONT}" font-size="9.2" font-weight="{fw}" fill="{fill_txt}">{_esc(lbl)}</text>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 3}" width="{bar_max_w}" height="17" rx="4" fill="#f3f2ed"/>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 3}" width="{bw:.1f}" height="17" rx="4" fill="{color}"/>'
        )
        if bold:
            badge = f"-{_pct(ovb['improvement_pct'], 0, lang)}"
            parts.append(
                f'<text x="{bar_x + bw - 5:.1f}" y="{y + 14.5}" text-anchor="end" font-family="{FONT}" font-size="8.2" font-weight="700" fill="#ffffff">{_esc(badge)}</text>'
            )
        val_txt = f"{_tl_k(mae, lang)} ({_pct(mape, 1, lang)})"
        parts.append(
            f'<text x="{bar_x + bar_max_w + 6}" y="{y + 15}" font-family="{FONT}" font-size="8.8" font-weight="{fw}" fill="{fill_txt}">{_esc(val_txt)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _svg_shap_bars(sd: dict, lang: str) -> str:
    """Clean, instantly readable horizontal SHAP feature-importance bars with typical price impact."""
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

    FONT = "Segoe UI Variable, Segoe UI, Inter, system-ui, sans-serif"
    w, h = 368, 160
    label_x, bar_x, bar_max_w = 0, 122, 134
    div_x = 266
    pill_cx = 318
    max_share = 46.0
    row_h = 24
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">']
    parts.append(
        f'<text x="{bar_x}" y="11" font-family="{FONT}" font-size="8.2" font-weight="700" fill="#57534e">{"Karar Ağırlığı" if tr else "Decision Share"}</text>'
    )
    parts.append(
        f'<text x="{pill_cx}" y="11" text-anchor="middle" font-family="{FONT}" font-size="8.4" font-weight="700" fill="#047857">{"Tipik Fiyat Etkisi" if tr else "Typical Price Shift"}</text>'
    )
    parts.append(
        f'<line x1="{div_x}" y1="3" x2="{div_x}" y2="{h - 4}" stroke="#e4e2dd" stroke-width="1"/>'
    )
    for i, (lbl, share, typ, col) in enumerate(rows):
        y = 18 + i * row_h
        bw = (share / max_share) * bar_max_w
        bold = i == 0
        fw = "700" if bold else "500"
        parts.append(
            f'<text x="{label_x}" y="{y + 13}" font-family="{FONT}" font-size="9" font-weight="{fw}" fill="#292524">{_esc(lbl)}</text>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 2}" width="{bar_max_w}" height="15" rx="4" fill="#f3f2ed"/>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 2}" width="{bw:.1f}" height="15" rx="4" fill="{col}" fill-opacity="0.9"/>'
        )
        share_s = _pct(share, 1, lang)
        if bw >= 32:
            parts.append(
                f'<text x="{bar_x + bw - 5:.1f}" y="{y + 12.5}" text-anchor="end" font-family="{FONT}" font-size="8.1" font-weight="700" fill="#ffffff">{_esc(share_s)}</text>'
            )
        else:
            parts.append(
                f'<text x="{bar_x + bw + 4.5:.1f}" y="{y + 12.5}" font-family="{FONT}" font-size="8.1" font-weight="700" fill="#44403c">{_esc(share_s)}</text>'
            )
        if typ is not None:
            typ_s = f"±{_pct(typ, 1, lang)}"
            pill_w = 58
            pill_x = pill_cx - pill_w / 2
            if i == 0:
                p_fill, p_stroke, p_txt = "#ecfdf5", "#6ee7b7", "#047857"
            elif i == 1:
                p_fill, p_stroke, p_txt = "#f0fdfa", "#99f6e4", "#0f766e"
            else:
                p_fill, p_stroke, p_txt = "#f5f4ef", "#d6d3c9", "#18181b"
            parts.append(
                f'<rect x="{pill_x:.1f}" y="{y + 1}" width="{pill_w}" height="17" rx="8.5" fill="{p_fill}" stroke="{p_stroke}" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{pill_cx}" y="{y + 12.7}" text-anchor="middle" font-family="{FONT}" font-size="8.8" font-weight="700" fill="{p_txt}">{_esc(typ_s)}</text>'
            )
        else:
            parts.append(
                f'<text x="{pill_cx}" y="{y + 12.7}" text-anchor="middle" font-family="{FONT}" font-size="8.1" font-weight="500" fill="#78716c">{"marka ~%0" if tr else "brand ~0%"}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def _svg_coverage(sd: dict, lang: str) -> str:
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

    FONT = "Segoe UI Variable, Segoe UI, Inter, system-ui, sans-serif"
    w, h = 382, 146
    pad_l, pad_r, pad_t, pad_b = 28, 8, 16, 26
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    ymin, ymax = 60.0, 100.0

    def y_of(v: float) -> float:
        return pad_t + ph * (1.0 - (v - ymin) / (ymax - ymin))

    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">']
    for tick in (60, 70, 80, 90, 100):
        yt = y_of(tick)
        col = "#18181b" if tick == 90 else "#e7e5e0"
        dash = ' stroke-dasharray="3.5 2.5"' if tick == 90 else ""
        sw = "1.2" if tick == 90 else "0.8"
        parts.append(f'<line x1="{pad_l}" y1="{yt:.1f}" x2="{w - pad_r}" y2="{yt:.1f}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        parts.append(
            f'<text x="{pad_l - 4}" y="{yt + 3:.1f}" text-anchor="end" font-family="{FONT}" font-size="7.8" fill="#78716c">{f"%{tick}" if tr else f"{tick}%"}</text>'
        )

    slot = pw / len(groups)
    bw = 16
    for i, (lbl, s_val, sc_val) in enumerate(groups):
        cx = pad_l + i * slot + slot / 2
        x1 = cx - bw - 1.5
        x2 = cx + 1.5
        y1, y2 = y_of(s_val), y_of(sc_val)
        yb = y_of(ymin)
        parts.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bw}" height="{yb - y1:.1f}" rx="2.5" fill="#b8b5ad"/>')
        parts.append(f'<rect x="{x2:.1f}" y="{y2:.1f}" width="{bw}" height="{yb - y2:.1f}" rx="2.5" fill="#059669"/>')
        if i in (0, 4, 5):
            if i == 5:
                parts.append(
                    f'<text x="{x1 + bw / 2:.1f}" y="{y1 + 10.5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="7.3" font-weight="700" fill="#ffffff">{_dec(s_val, 0, lang)}</text>'
                )
                parts.append(
                    f'<text x="{x2 + bw / 2:.1f}" y="{y2 + 10.5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="7.3" font-weight="700" fill="#ffffff">{_dec(sc_val, 1, lang)}</text>'
                )
            else:
                parts.append(
                    f'<text x="{x1 + bw / 2:.1f}" y="{y1 - 3:.1f}" text-anchor="middle" font-family="{FONT}" font-size="7.5" font-weight="600" fill="#57534e" paint-order="stroke" stroke="#ffffff" stroke-width="3">{_dec(s_val, 0, lang)}</text>'
                )
                parts.append(
                    f'<text x="{x2 + bw / 2:.1f}" y="{y2 - 3.5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="7.8" font-weight="700" fill="#047857" paint-order="stroke" stroke="#ffffff" stroke-width="3">{_dec(sc_val, 1, lang)}</text>'
                )
        parts.append(
            f'<text x="{cx:.1f}" y="{h - 10}" text-anchor="middle" font-family="{FONT}" font-size="8.2" fill="#44403c">{_esc(lbl)}</text>'
        )

    parts.append('<rect x="148" y="1" width="8" height="8" rx="2" fill="#b8b5ad"/>')
    parts.append(f'<text x="159" y="8" font-family="{FONT}" font-size="8" fill="#57534e">{"Sabit bant (eski)" if tr else "Fixed band (old)"}</text>')
    parts.append('<rect x="234" y="1" width="8" height="8" rx="2" fill="#059669"/>')
    parts.append(f'<text x="245" y="8" font-family="{FONT}" font-size="8" font-weight="600" fill="#18181b">{"Araca özel (yeni)" if tr else "Adaptive (new)"}</text>')
    parts.append('<line x1="322" y1="5" x2="334" y2="5" stroke="#18181b" stroke-width="1.2" stroke-dasharray="3 2"/>')
    parts.append(f'<text x="338" y="8" font-family="{FONT}" font-size="8" font-weight="600" fill="#18181b">{"Hedef %90" if tr else "Goal 90%"}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_reliability(sd: dict, lang: str) -> str:
    tr = lang == "tr"
    FONT = "Segoe UI Variable, Segoe UI, Inter, system-ui, sans-serif"
    by_shown = [r for r in sd["errors"]["interval"]["hit_probability"]["by_shown"] if r["shown"] >= 3]
    w, h = 316, 118
    pad_l, pad_r, pad_t, pad_b = 26, 8, 12, 24
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    def y_of(v: float) -> float:
        return pad_t + ph * (1.0 - v / 100.0)

    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">']
    for tick in (0, 25, 50, 75, 100):
        yt = y_of(tick)
        parts.append(f'<line x1="{pad_l}" y1="{yt:.1f}" x2="{w - pad_r}" y2="{yt:.1f}" stroke="#e7e5e0" stroke-width="0.8"/>')
        if tick in (0, 50, 100):
            parts.append(
                f'<text x="{pad_l - 4}" y="{yt + 3:.1f}" text-anchor="end" font-family="{FONT}" font-size="7.6" fill="#78716c">{f"%{tick}" if tr else f"{tick}%"}</text>'
            )

    slot = pw / len(by_shown)
    bw = 22
    pts = []
    for i, r in enumerate(by_shown):
        cx = pad_l + i * slot + slot / 2
        val = float(r["observed_pct"])
        yb = y_of(0)
        yt = y_of(val)
        col = "#059669" if r["shown"] >= 8 else ("#0d9488" if r["shown"] >= 6 else "#d97706")
        parts.append(f'<rect x="{cx - bw / 2:.1f}" y="{yt:.1f}" width="{bw}" height="{yb - yt:.1f}" rx="3" fill="{col}" fill-opacity="0.88"/>')
        parts.append(
            f'<text x="{cx:.1f}" y="{yt - 3.5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="7.9" font-weight="700" fill="#18181b">{_pct(val, 0, lang)}</text>'
        )
        lbl = f"{r['shown']}/10"
        parts.append(
            f'<text x="{cx:.1f}" y="{h - 9}" text-anchor="middle" font-family="{FONT}" font-size="8.1" font-weight="600" fill="#44403c">{lbl}</text>'
        )
        exp_val = min(95.0, r["shown"] * 10.0 + 5.0)
        pts.append(f"{cx:.1f},{y_of(exp_val):.1f}")

    parts.append(
        f'<polyline points="{" ".join(pts)}" fill="none" stroke="#18181b" stroke-width="1.2" stroke-dasharray="3 2.5" opacity="0.55"/>'
    )
    parts.append("</svg>")
    return "".join(parts)


def render_html(sd: dict, lang: str) -> str:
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

    title = (
        "İkinci El Araç Fiyat Tahmini ve Güven Aralığı Sistemi"
        if tr else
        "Used Car Price Prediction & Confidence Range System"
    )
    subtitle = (
        f"Ocak - Haziran 2026 ({ov['n_snapshots']} tarama) | "
        f"{_int_fmt(ov['n_listings'], lang)} tekil TR plakalı BMW ve Audi ilanı | "
        f"Fiyat tahmini, güven bandı ve açıklanabilirlik"
        if tr else
        f"Jan - Jun 2026 ({ov['n_snapshots']} scrapes) | "
        f"{_int_fmt(ov['n_listings'], lang)} unique TR-plated BMW & Audi listings | "
        f"Pricing, confidence range & explainability"
    )
    meta_top = f"BMW {_int_fmt(ov['brands']['bmw'], lang)} | Audi {_int_fmt(ov['brands']['audi'], lang)}"
    meta_bot = (
        f"Ortanca {_tl_m(ov['price']['median'], 2, lang)} | Üst sınır {_tl_m(ov['price']['cap'], 1, lang)}"
        if tr else
        f"Median {_tl_m(ov['price']['median'], 2, lang)} | Price cap {_tl_m(ov['price']['cap'], 1, lang)}"
    )

    kpis = [
        (
            "ORTALAMA TAHMİN HATASI" if tr else "AVERAGE PREDICTION ERROR",
            f"{_tl_k(lgb['mae'], lang)} ({_pct(lgb['mape'], 1, lang)})",
            (f"Tipik hata {_pct(er['abs_resid_median_pct'], 1, lang)}, fiyat farklarının {_pct(lgb['r2'] * 100, 1, lang)}'ünü açıklar (R²)"
             if tr else
             f"Typical error {_pct(er['abs_resid_median_pct'], 1, lang)}, explains {_pct(lgb['r2'] * 100, 1, lang)} of price variance (R²)"),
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
             f"~90% across every tier, tighter on {_pct(iv['scale']['narrower_than_single_pct'], 1, lang)} of ads"),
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

    kpi_html = []
    for lbl, big, sub, primary in kpis:
        cls = "kpi kpi-primary" if primary else "kpi"
        kpi_html.append(
            f'<div class="{cls}"><div class="kpi-lbl">{_esc(lbl)}</div>'
            f'<div class="kpi-val">{_esc(big)}</div>'
            f'<div class="kpi-sub">{_esc(sub)}</div></div>'
        )

    sec_pipeline = "SİSTEM NASIL ÇALIŞIYOR?" if tr else "HOW THE SYSTEM WORKS"
    sec_model_t = "Model, Emsal Ortancasından Ne Kadar İyi?" if tr else "How Much Does ML Beat Comparable Median?"
    sec_model_s = "Daha önce görmediği ilanlarda ortalama TL ve yüzde hatası" if tr else "Average currency and percentage error on unseen listings"
    model_note = (
        f"<strong>100 araçlık stokta ~{_tl_m(ovb['gap_100_cars_m'] * 1e6, 1, lang)}</strong> daha az toplam hata. "
        f"Aynı model ve yıldan emsali bulunan ilanlarda ({_pct(smb['share_pct'], 1, lang)}) bile "
        f"model <strong>{_pct(smb['improvement_pct'], 1, lang)} daha isabetli</strong> ({_tl_k(smb['baseline_mae'], lang)} → {_tl_k(smb['model_mae'], lang)})."
        if tr else
        f"<strong>~{_tl_m(ovb['gap_100_cars_m'] * 1e6, 1, lang)} lower total error</strong> per 100-car inventory. "
        f"Even where exact model+year comparables exist ({_pct(smb['share_pct'], 1, lang)}), "
        f"LightGBM cuts error by <strong>{_pct(smb['improvement_pct'], 1, lang)}</strong> ({_tl_k(smb['baseline_mae'], lang)} → {_tl_k(smb['model_mae'], lang)})."
    )

    sec_drivers_t = "Fiyatı En Çok Ne Belirliyor?" if tr else "What Drives Price Most?"
    sec_drivers_s = (
        "Modelin karar ağırlığı (SHAP) ve araç fiyatını tipik oynatma oranı"
        if tr else
        "Model decision share (SHAP) and typical price shift per feature"
    )
    hed_age = _spct(hed_terms["age"]["model_control"]["pct"], 1, lang)
    hed_km = _spct(hed_terms["km100k"]["model_control"]["pct"], 1, lang)
    hed_heavy = _spct(hed_terms["heavy_damage"]["model_control"]["pct"], 1, lang)
    hed_chg = _spct(hed_terms["changed"]["model_control"]["pct"], 1, lang)
    hed_pnt = _spct(hed_terms["painted"]["model_control"]["pct"], 1, lang)
    shap_note = (
        f"<strong>Aynı araç modelinde ortalama fark:</strong> +1 yıl yaş <strong>{hed_age}</strong> | "
        f"+100 bin km <strong>{hed_km}</strong> | ağır hasar <strong>{hed_heavy}</strong> | "
        f"değişen parça <strong>{hed_chg}</strong> | boyalı parça <strong>{hed_pnt}</strong>."
        if tr else
        f"<strong>Same-model average impact:</strong> +1 yr age <strong>{hed_age}</strong> | "
        f"+100k km <strong>{hed_km}</strong> | heavy damage <strong>{hed_heavy}</strong> | "
        f"replaced panel <strong>{hed_chg}</strong> | painted panel <strong>{hed_pnt}</strong>."
    )

    sec_cov_t = "Neden Tek Fiyat Yerine Araca Özel Bant?" if tr else "Why Pair Each Estimate with an Adaptive Range?"
    sec_cov_s = (
        "Fiyatın verilen bandın içinde kalma oranı (hedef: 10 araçtan 9'u, yani %90)"
        if tr else
        "Share of actual prices inside the range (goal: 9 out of 10 cars, or 90%)"
    )
    cov_note = (
        f"Sabit bant ucuz araçlarda <strong>{_pct(iv['coverage_by_quartile']['Q1']['single_pct'], 1, lang)}</strong>, emsalsizde <strong>{_pct(iv['single']['no_comparable_pct'], 1, lang)}</strong> "
        f"seviyesine düşer. Araca özel bant kolay araçta daralır (<strong>{_pct(iv['scale']['narrower_than_single_pct'], 1, lang)}</strong> ilanda daha dar, medyan {_pct(iv['scale']['width_median_pct'], 1, lang)}), zor araçta genişleyerek her fiyat grubunda ~%90'ı korur."
        if tr else
        f"A fixed band drops to <strong>{_pct(iv['coverage_by_quartile']['Q1']['single_pct'], 1, lang)}</strong> on cheap cars and <strong>{_pct(iv['single']['no_comparable_pct'], 1, lang)}</strong> on zero-comparable cars. "
        f"The adaptive band is narrower on <strong>{_pct(iv['scale']['narrower_than_single_pct'], 1, lang)}</strong> of cars (median {_pct(iv['scale']['width_median_pct'], 1, lang)}) and widens on hard ones to hold ~90% across price tiers."
    )

    sec_rel_t = "Model Ne Zaman Emin? (\"10'da N\" Puanı)" if tr else "When to Trust the Estimate (\"N of 10\" Score)"
    sec_rel_s = (
        "Verilen güven puanı yükseldikçe tahminin ±%10 içinde tutma oranı"
        if tr else
        "Observed share of listings landing within ±10% at each confidence score"
    )
    fwd_title = (
        f"Yeni Zaman Testi ({_int_fmt(fwd['train_n'], lang)} eski → {_int_fmt(fwd['test_n'], lang)} yeni ilan)"
        if tr else
        f"Fresh Time Test ({_int_fmt(fwd['train_n'], lang)} earlier → {_int_fmt(fwd['test_n'], lang)} fresh ads)"
    )
    fwd_body = (
        f"Daha önce görmediği <strong>{fwd['test_snap']}</strong> ilanlarında hata yalnız <strong>{_pct(fwd['oof_same_mape'], 2, lang)} → {_pct(fwd['mape'], 2, lang)}</strong> (+{_dec(fwd['mape_difference'], 2, lang)} puan) oynadı.<br>"
        f"Fiyat bandı %90 hedefe karşı <strong>{_pct(fwd['scale_coverage_pct'], 1, lang)}</strong>'e indi (emsalsizde <strong>{_pct(fwd['scale_no_comparable_coverage_pct'], 1, lang)}</strong>) | Fiyatların <strong>{_pct(fwd['hit_mean_observed_pct'], 1, lang)}</strong>'i ±%10 içinde kaldı."
        if tr else
        f"On unseen <strong>{fwd['test_snap']}</strong> listings, error moved only <strong>{_pct(fwd['oof_same_mape'], 2, lang)} → {_pct(fwd['mape'], 2, lang)}</strong> (+{_dec(fwd['mape_difference'], 2, lang)} pts).<br>"
        f"Price band dipped to <strong>{_pct(fwd['scale_coverage_pct'], 1, lang)}</strong> vs 90% goal (no match <strong>{_pct(fwd['scale_no_comparable_coverage_pct'], 1, lang)}</strong>) | <strong>{_pct(fwd['hit_mean_observed_pct'], 1, lang)}</strong> landed within ±10%."
    )

    sec_play_t = "İş Kararı: Ne Zaman Otomatik, Ne Zaman Uzman?" if tr else "Business Playbook: Automate vs Human Review"
    play_items = (
        [
            ("ok", "<strong>Birincil fiyat referansı olarak kullan:</strong> Piyasada 20+ benzeri bulunan BMW ve Audi araçlar ile güven puanı <code>8/10</code> veya <code>9/10</code> çıkan ilanlar."),
            ("warn", f"<strong>Uzman onayına yönlendir:</strong> En ucuz %25 dilimi (&lt; {_tl_m(ov['price']['p25'], 2, lang)}, tipik sapma {_pct(qs['Q1']['median_abs_pct'], 1, lang)}), 18 yaş üstü, üst/spor (F ve S) sınıf, emsalsiz araçlar veya <code>5/10</code> ve altı puan."),
            ("info", f"<strong>Lira riski pahalı araçta yoğunlaşır:</strong> En pahalı %25 diliminde yüzde hata en düşük ({_pct(qs['Q4']['median_abs_pct'], 1, lang)}) ama toplam TL hatasının <strong>{_pct(qs['Q4']['tl_share_pct'], 1, lang)}</strong>'u (araç başı ortalama {_tl_k(qs['Q4']['mae'], lang)}) buradan gelir."),
        ]
        if tr else
        [
            ("ok", "<strong>Use as primary pricing guide:</strong> Well-covered BMW & Audi cars (20+ comparables) and listings scoring <code>8/10</code> or <code>9/10</code> confidence."),
            ("warn", f"<strong>Flag for specialist review:</strong> Cheapest 25% (&lt; {_tl_m(ov['price']['p25'], 2, lang)}, median {_pct(qs['Q1']['median_abs_pct'], 1, lang)} error), 18+ yrs, luxury/sports (F/S), zero-comparable models, or <code>≤ 5/10</code>."),
            ("info", f"<strong>Currency risk concentrates at the top:</strong> Costliest 25% of cars have the lowest % error ({_pct(qs['Q4']['median_abs_pct'], 1, lang)}) yet carry <strong>{_pct(qs['Q4']['tl_share_pct'], 1, lang)}</strong> of total currency error (avg. {_tl_k(qs['Q4']['mae'], lang)}/car)."),
        ]
    )

    sec_lim_t = "Mühendislik ve Sistem Tasarımı" if tr else "Engineering & System Design"
    lim_items = (
        [
            ("ok", "<strong>Uçtan uca canlı sistem:</strong> Otomatik veri temizliği, tek merkezden beslenen iki dilli etkileşimli web raporları ve canlı fiyat tahmin arayüzü."),
            ("ok", "<strong>Model ve özellik doğrulaması:</strong> CatBoost ile aynı doğrulukta çalışan LightGBM seçildi; marka adı çıkarıldığında hata değişmediği ablasyonla doğrulandı."),
            ("info", "<strong>Açıklanabilir karar yapısı:</strong> Her tahminin hangi özellikten ne kadar etkilendiği SHAP ile ayrıştırılır ve yeni taramalar geldikçe performans izlenebilir."),
        ]
        if tr else
        [
            ("ok", "<strong>End-to-end live system:</strong> Automated data pipeline, bilingual interactive web reports fed from a single source, and a live price predictor UI."),
            ("ok", "<strong>Model & feature validation:</strong> LightGBM matched CatBoost accuracy with a simpler workflow; ablation confirmed brand alone adds virtually zero error reduction."),
            ("info", "<strong>Explainable decisions:</strong> Every prediction is decomposed with SHAP feature attributions and can be tracked on fresh snapshots over time."),
        ]
    )

    def render_bullets(items: list[tuple[str, str]]) -> str:
        out = []
        for kind, body in items:
            out.append(f'<li class="b-{kind}"><span class="dot"></span><div>{body}</div></li>')
        return '<ul class="bullets">' + "".join(out) + "</ul>"

    footer_l = (
        "Sadık Çoban | İkinci El Araç Fiyat Tahmini Portföy Özeti"
        if tr else
        "Sadık Çoban | Used Car Price Prediction Portfolio Brief"
    )
    footer_r = "github.com/sadik-coban/car-price-prediction-pipeline"
    print_btn = "PDF / Yazdır (A4)" if tr else "Print / Save A4 PDF"

    rendered = f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{_esc(title)}</title>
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
    --mono: 'Segoe UI Variable', 'Segoe UI', 'Inter', system-ui, -apple-system, sans-serif;
  }}
  @page {{
    size: A4 portrait;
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
    background: #e7e5df;
    color: var(--ink);
    font-family: var(--sans);
    line-height: 1.38;
  }}
  .toolbar {{
    position: fixed;
    top: 14px;
    right: 18px;
    z-index: 20;
    display: flex;
    gap: 8px;
  }}
  .toolbar button {{
    border: 1px solid var(--green-dark);
    background: var(--green);
    color: #fff;
    font-family: var(--sans);
    font-size: 12px;
    font-weight: 600;
    padding: 7px 13px;
    border-radius: 8px;
    cursor: pointer;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.14);
  }}
  .sheet {{
    width: 794px;
    height: 1123px;
    margin: 18px auto;
    padding: 24px 28px 18px;
    background: var(--paper);
    box-shadow: 0 10px 34px rgba(24, 24, 27, 0.14);
    display: flex;
    flex-direction: column;
    gap: 13px;
    overflow: hidden;
  }}
  @media print {{
    html, body {{ background: var(--paper); }}
    .toolbar {{ display: none !important; }}
    .sheet {{ margin: 0; box-shadow: none; page-break-after: avoid; }}
  }}
  body.export-mode {{ background: var(--paper); }}
  body.export-mode .toolbar {{ display: none !important; }}
  body.export-mode .sheet {{ margin: 0; box-shadow: none; }}

  /* Header */
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    padding-bottom: 10px;
    border-bottom: 2px solid var(--green);
  }}
  h1 {{
    font-size: 20.5px;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.15;
    color: var(--ink);
  }}
  .subtitle {{
    margin-top: 4px;
    font-size: 9.7px;
    color: var(--muted);
  }}
  .meta-box {{
    text-align: right;
    flex-shrink: 0;
    font-family: var(--mono);
    font-size: 9px;
    color: var(--muted);
    background: var(--subtle);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 6px 10px;
    line-height: 1.5;
  }}
  .meta-box strong {{ color: var(--ink); }}

  /* KPI Grid */
  .kpis {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 9px 11px;
  }}
  .kpi-primary {{
    background: linear-gradient(135deg, #ecfdf5 0%, #ffffff 78%);
    border-color: #6ee7b7;
  }}
  .kpi-lbl {{
    font-family: var(--mono);
    font-size: 7.9px;
    font-weight: 700;
    letter-spacing: 0.03em;
    color: var(--muted);
    margin-bottom: 3px;
  }}
  .kpi-primary .kpi-lbl {{ color: var(--green-dark); }}
  .kpi-val {{
    font-family: var(--sans);
    font-size: 15.2px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
  }}
  .kpi-primary .kpi-val {{ color: var(--green-dark); }}
  .kpi-sub {{
    margin-top: 3px;
    font-size: 8.5px;
    color: var(--muted);
    line-height: 1.32;
  }}

  /* Sections & Cards */
  .section-label {{
    font-family: var(--mono);
    font-size: 8.5px;
    font-weight: 700;
    letter-spacing: 0.07em;
    color: var(--muted);
    margin-bottom: 5px;
  }}
  .pipeline-wrap {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 8px 11px 6px;
  }}
  .grid-2a {{
    display: grid;
    grid-template-columns: 0.94fr 1.06fr;
    gap: 11px;
  }}
  .grid-2b {{
    display: grid;
    grid-template-columns: 1.12fr 0.88fr;
    gap: 11px;
  }}
  .grid-2c {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 11px;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 11px 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 7px;
  }}
  .card-head h2 {{
    font-size: 12.2px;
    font-weight: 750;
    letter-spacing: -0.01em;
    color: var(--ink);
  }}
  .card-head p {{
    font-size: 8.7px;
    color: var(--muted);
    margin-top: 1px;
  }}
  .note {{
    font-size: 8.7px;
    color: #44403c;
    background: var(--subtle);
    border-radius: 6px;
    padding: 6.5px 8.5px;
    line-height: 1.4;
  }}
  .note strong {{ color: var(--ink); }}
  .fwd-box {{
    background: var(--amber-soft);
    border: 1px solid #fcd34d;
    border-radius: 7px;
    padding: 7px 9px;
    font-size: 8.4px;
    color: #44403c;
    line-height: 1.42;
  }}
  .fwd-title {{
    font-family: var(--mono);
    font-size: 8.1px;
    font-weight: 700;
    color: #b45309;
    margin-bottom: 2px;
    white-space: nowrap;
  }}
  .fwd-box strong {{ color: var(--ink); font-family: var(--mono); }}

  /* Bullets */
  .bullets {{
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 6.5px;
  }}
  .bullets li {{
    display: flex;
    align-items: flex-start;
    gap: 7px;
    font-size: 8.8px;
    color: #3f3f46;
    line-height: 1.4;
  }}
  .bullets strong {{ color: var(--ink); }}
  .bullets code {{
    font-family: var(--sans);
    font-size: 8.3px;
    font-weight: 700;
    background: var(--subtle);
    border: 1px solid var(--line);
    border-radius: 4px;
    padding: 0 4px;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
  }}
  .dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-top: 4px;
    flex-shrink: 0;
  }}
  .b-ok .dot {{ background: var(--green); }}
  .b-warn .dot {{ background: var(--amber); }}
  .b-info .dot {{ background: var(--blue); }}

  /* Footer */
  .footer {{
    margin-top: auto;
    padding-top: 7px;
    border-top: 1px solid var(--line);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--mono);
    font-size: 8.2px;
    color: var(--muted);
  }}
</style>
</head>
<body>
  <script>if (location.search.includes('export=1')) document.body.classList.add('export-mode');</script>
  <div class="toolbar">
    <button onclick="window.print()">{_esc(print_btn)}</button>
  </div>
  <main class="sheet">
    <header class="header">
      <div>
        <h1>{_esc(title)}</h1>
        <p class="subtitle">{_esc(subtitle)}</p>
      </div>
      <div class="meta-box">
        <div><strong>{_esc(meta_top)}</strong></div>
        <div>{_esc(meta_bot)}</div>
      </div>
    </header>

    <section class="kpis">
      {"".join(kpi_html)}
    </section>

    <section class="pipeline-wrap">
      <div class="section-label">{_esc(sec_pipeline)}</div>
      {_svg_pipeline(sd, lang)}
    </section>

    <section class="grid-2a">
      <article class="card">
        <div class="card-head">
          <h2>{_esc(sec_model_t)}</h2>
          <p>{_esc(sec_model_s)}</p>
        </div>
        {_svg_model_bars(sd, lang)}
        <div class="note">{model_note}</div>
      </article>

      <article class="card">
        <div class="card-head">
          <h2>{_esc(sec_drivers_t)}</h2>
          <p>{_esc(sec_drivers_s)}</p>
        </div>
        {_svg_shap_bars(sd, lang)}
        <div class="note">{shap_note}</div>
      </article>
    </section>

    <section class="grid-2b">
      <article class="card">
        <div class="card-head">
          <h2>{_esc(sec_cov_t)}</h2>
          <p>{_esc(sec_cov_s)}</p>
        </div>
        {_svg_coverage(sd, lang)}
        <div class="note">{cov_note}</div>
      </article>

      <article class="card">
        <div class="card-head">
          <h2>{_esc(sec_rel_t)}</h2>
          <p>{_esc(sec_rel_s)}</p>
        </div>
        {_svg_reliability(sd, lang)}
        <div class="fwd-box">
          <div class="fwd-title">{_esc(fwd_title)}</div>
          <div>{fwd_body}</div>
        </div>
      </article>
    </section>

    <section class="grid-2c">
      <article class="card">
        <div class="card-head">
          <h2>{_esc(sec_play_t)}</h2>
        </div>
        {render_bullets(play_items)}
      </article>

      <article class="card">
        <div class="card-head">
          <h2>{_esc(sec_lim_t)}</h2>
        </div>
        {render_bullets(lim_items)}
      </article>
    </section>

    <footer class="footer">
      <span>{_esc(footer_l)}</span>
      <span>{_esc(footer_r)}</span>
    </footer>
  </main>
</body>
</html>
"""
    for forbidden in ("·", "—", "–"):
        assert forbidden not in rendered, f"Forbidden punctuation {forbidden!r} found in {lang} infographic"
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


def _export_assets(html_path: Path, browser: Path) -> None:
    uri = html_path.resolve().as_uri()
    pdf_path = html_path.with_suffix(".pdf")
    png_path = html_path.with_suffix(".png")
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
    subprocess.run(
        common
        + [
            "--window-size=794,1123",
            "--force-device-scale-factor=2",
            f"--screenshot={png_path}",
            f"{uri}?export=1",
        ],
        check=True,
        capture_output=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build TR/EN A4 HTML/SVG infographics from site_data.json")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--export", action="store_true", help="Also export 2x PNG and A4 PDF via headless Edge/Chrome")
    args = ap.parse_args(argv)

    sd = json.loads(args.data.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    browser = _find_browser() if args.export else None
    if args.export and browser is None:
        print("Warning: no Edge/Chrome executable found; skipping PNG/PDF export.", file=sys.stderr)

    for lang in ("tr", "en"):
        out_html = args.out / f"infographic.{lang}.html"
        out_html.write_text(render_html(sd, lang), encoding="utf-8")
        print(f"Wrote {out_html}")
        if browser is not None:
            _export_assets(out_html, browser)
            print(f"Exported {out_html.with_suffix('.png')} and {out_html.with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
