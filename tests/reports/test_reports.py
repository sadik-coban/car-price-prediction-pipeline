"""
Freshness, TR/EN parity, baseline provenance, privacy, and semantic-gate tests
for reports/site_data.json, reports/*.md, and reports/figures/*.png.
"""
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
TEMPLATES = REPORTS / "templates"
FIGURES = REPORTS / "figures"
BASELINES = ROOT / "tests" / "baselines"

sys.path.insert(0, str(ROOT / "tools"))
import build_reports  # noqa: E402

PLACEHOLDER_RE = re.compile(r"\{\{([a-z0-9_]+)\}\}")
HEADING_RE = re.compile(r"^(#{1,6})\s+", re.MULTILINE)
FIGURE_REF_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
FIGURE_LINE_RE = re.compile(r"^!\[([^\]]*)\]\(figures/(tr|en)-([a-z0-9-]+)\.png\)$")


def _lf_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def test_reports_match_fresh_rebuild(tmp_path):
    """Rendered reports match a clean rebuild from site_data.json and YAML templates."""
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "build_reports.py"), "--out", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert r.returncode == 0, r.stderr
    for name in ("business", "technical"):
        for lang in ("tr", "en"):
            fname = f"{name}.{lang}.md"
            assert _lf_bytes(tmp_path / fname) == _lf_bytes(REPORTS / fname), (
                f"{fname} is stale or hand-edited; run python tools/build_reports.py"
            )


def test_site_data_matches_baseline_digests():
    """reports/site_data.json provenance digests match tests/baselines/*.json."""
    doc = json.loads((REPORTS / "site_data.json").read_text(encoding="utf-8"))
    recorded = doc["_meta"]["baseline_digests"]
    actual = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(BASELINES.glob("*.json"))}
    assert recorded == actual


def test_site_data_strict_json_and_privacy():
    """site_data.json uses strict JSON and neither JSON nor reports leak ad_id or description_text."""
    raw_json = (REPORTS / "site_data.json").read_text(encoding="utf-8")

    def reject_const(tok):
        raise ValueError(f"Non-standard JSON constant: {tok}")

    json.loads(raw_json, parse_constant=reject_const)
    assert "ad_id" not in raw_json
    assert "description_text" not in raw_json

    for md in REPORTS.glob("*.md"):
        txt = md.read_text(encoding="utf-8")
        assert "ad_id" not in txt, md.name
        assert "description_text" not in txt, md.name


def test_tr_en_structural_and_placeholder_parity():
    """TR and EN templates share placeholder keys, and rendered docs share headings, figure order, and clean text."""
    for name in ("business", "technical"):
        tpl = yaml.safe_load((TEMPLATES / f"{name}.yaml").read_text(encoding="utf-8"))
        for sec in tpl["sections"]:
            tr_keys = set(PLACEHOLDER_RE.findall(sec["tr"]["heading"] + "\n" + sec["tr"]["body"]))
            en_keys = set(PLACEHOLDER_RE.findall(sec["en"]["heading"] + "\n" + sec["en"]["body"]))
            assert tr_keys == en_keys, f"{name}.yaml section {sec['id']} TR/EN placeholder mismatch: {tr_keys ^ en_keys}"

        docs = {lang: (REPORTS / f"{name}.{lang}.md").read_text(encoding="utf-8") for lang in ("tr", "en")}
        levels = {lang: [len(m) for m in HEADING_RE.findall(txt)] for lang, txt in docs.items()}
        assert levels["tr"] == levels["en"], f"{name} TR/EN heading level mismatch"

        slugs = {}
        for lang, txt in docs.items():
            assert "{{" not in txt and "}}" not in txt, f"{name}.{lang}.md has unresolved delimiters"
            assert not re.search(r"\b(None|NaN|TBD)\b", txt), f"{name}.{lang}.md contains placeholder sentinel"
            assert "%%" not in txt, f"{name}.{lang}.md has double percent sign"

            refs = FIGURE_REF_RE.findall(txt)
            line_slugs = []
            for ref in refs:
                matching = [line for line in txt.splitlines() if ref in line]
                assert len(matching) == 1, f"{name}.{lang}.md figure ref {ref} not isolated on one line"
                m = FIGURE_LINE_RE.match(matching[0].strip())
                assert m, f"{name}.{lang}.md figure line invalid for ReportView: {matching[0]}"
                assert m.group(2) == lang
                line_slugs.append(m.group(3))
            slugs[lang] = line_slugs
        assert slugs["tr"] == slugs["en"], f"{name} TR/EN figure slug order mismatch"


def test_figure_inventory_no_missing_or_orphan():
    """Every referenced figure exists on disk and zero unreferenced PNGs sit in reports/figures."""
    referenced = set()
    for md in REPORTS.glob("*.md"):
        for line in md.read_text(encoding="utf-8").splitlines():
            m = FIGURE_LINE_RE.match(line.strip())
            if m:
                referenced.add(f"{m.group(2)}-{m.group(3)}.png")
    on_disk = {p.name for p in FIGURES.glob("*.png")}
    assert referenced == on_disk, f"Missing: {sorted(referenced - on_disk)} | Orphan: {sorted(on_disk - referenced)}"


def test_semantic_gates_pass_and_catch_flip():
    """Semantic sanity gates pass on current site_data and fail when directional facts flip."""
    site_data = json.loads((REPORTS / "site_data.json").read_text(encoding="utf-8"))
    build_reports.check_semantic_gates(site_data)

    flipped = copy.deepcopy(site_data)
    flipped["shap"]["spearman"]["age"] = 0.5
    with pytest.raises(ValueError, match="Spearman"):
        build_reports.check_semantic_gates(flipped)


@pytest.mark.data
def test_site_data_matches_live_rebuild(tmp_path):
    """Re-running tools/build_site_data.py --skip-figures produces identical site_data.json."""
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "build_site_data.py"), "--out", str(tmp_path), "--skip-figures"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert r.returncode == 0, r.stderr
    rebuilt = json.loads((tmp_path / "site_data.json").read_text(encoding="utf-8"))
    committed = json.loads((REPORTS / "site_data.json").read_text(encoding="utf-8"))
    assert rebuilt == committed
