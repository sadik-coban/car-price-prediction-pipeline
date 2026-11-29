"""
test_real_data_cleaning_sentences.py
1. defterin (veri ve temizlik) metnindeki nitel cümleler, gerçek veride (data işareti). Hesaplar defterdeki hücrelerle
aynı çağrılar ve tanımlar. Defterin başlık sayıları (tests/baselines/) tek tek sayıları korur; bu testler tabloların
okunuşunu korur: sıra, yön, "çoğu", "az", "yakın / uzak". İlan başına son satır, toplama filtrelerinin sınırları, ham
hasar cevaplarının veritabanının bayraklarıyla aynı olması ve motor değeri kolonları test_real_data.py'de; burada
tekrarlanmaz.
  - Kurulum: taramaların satır sayısı benzer; son taramanın her satırı kendi ilanı, ilk taramanınkilerin çoğu değil;
    araç modeli adı seriden çok daha ince; hasar 3 durum ve 9 sayı kolonuyla giriyor (Özet 5); tavan neredeyse hiç
    işlem görmemiş, kaput en sık işlem gören, boyalı ve değişen kaput tavan ve bagajdan belirgin sık.
  - 1.1-1.2: satır ile ilan farkı başka taramalardaki satırlar; ilanların önemli kısmı yeniden görülmüş, bir bölümünün
    fiyatı değişmiş; indirim zamdan sık; ilk fiyatına dönen çok az.
  - 1.3 ve Özet 1: fiyatlı satırların neredeyse hepsi TR; dışarıda kalanlar mavi ya da boş plakalı, hiçbiri iki türle
    birden değil; boş plakayla görülenlerin bir kısmı başka taramada TR; dışarıda kalan hiçbir ilan tabloda değil.
  - 1.4: en pahalı ilan tam tavanda, tavanın hemen altında da ilan var; en eski model yılında komşu yıla yakın sayıda
    ilan var, en büyük yaş toplama sınırının yaşı; yalnız birkaç SUV.
  - 2.1-2.2 ve Özet 4: güçte kural veritabanıyla aynı; hacimde tam olarak iki sınırlı aralıklarda değişiyor; iki ölçüde
    de kayda değer bir kısım aralıklı; açık uçlu az ve orada bilinen sınır kullanılıyor; hacimde üst sınır, güçte
    orta nokta en yakın aday.
  - 3: belirtilmemiş, orijinalden sonra en sık cevap; ilan başına dağılım iki uçlu (0 ve 13); aradakilerin
    çoğunda parçaların çoğu belirtilmemiş; belirtilmemiş tek parça orijinal, hepsi belirtilmemiş ilanda hasar sayıları
    0, boş ağır hasar kaydı 0.
  - 4.1: ağır hasar kaydı çoğunlukla belirtilmemiş; parça bayrakları her parçada küçük bir kısımda; ilk sahip ve hasar
    sayaçları neredeyse hiç boş değil.
  - 4.2: ham kolonların yaklaşık yarısı tahmin modelinde, çoğu parça bayrağı; atılanların sırası blok, ikiz,
    türetilmiş, kimlik; hiçbir kurala uymayanlar renk, satıcı tipi, takas ve garanti.
  - 4.3 ve Özet 6: boşluk yalnız çekiş, güç, hacim ve kasa tipinde ve küçük; kategorik "missing" tam olarak ham boşluk.
İlan numaraları yalnız eşleştirmede kullanılır; her sayım sayıya çevrilip öyle karşılaştırılır, böylece düşen bir
test ilan numarası basmaz.
"""
import json

import numpy as np
import pandas as pd
import pytest

from lib import cleaning, data, missing

MEASURES = ["engine_cc", "power_hp"]
CANDIDATES = ["lower", "mid", "upper"]
CHOSEN = {"engine_cc": "upper", "power_hp": "mid"}
BLOCK_RATE, BLOCK_DIST = 20, 0.02
FEATURE_SOURCES = {"vehicle_age": ["gb_year", "search_date"], "power_hp_val": ["power_hp_low", "power_hp_up"],
                   "engine_cc_val": ["engine_cc_up"], "segment": ["series", "model"]}
DAMAGE_FEATURES = ("roof_state", "hood_state", "trunk_state", "door_", "fender_", "bumper_")
FLAG_SUFFIXES = ("_degisen", "_boyali", "_lokal")
TWIN_BY_HAND = {"gb_body_type": "kb daha genel: gb kasa tipini koltuk sayısıyla birleştiriyor"}
IDENTITY = ["ad_id", "url", "listing_date", "ad_title", "location", "scraped_at", "description_text", "eids_model"]
DERIVED = ["engine_cc_low", "engine_cc_val", "engine_cc_is_range", "power_hp_val", "power_hp_is_range",
           "count_changed", "count_painted", "count_local_painted", "kb_paint_change_summary"]
CLASSES = ["model", "target", "identity", "derived", "twin", "quasi_constant", "mostly_missing", "block", "not_added"]


@pytest.fixture(scope="module")
def rows():
    """Defterin tarama satırları ve ilanları, ham ve türetilmiş (Kurulum)."""
    raw_listings = data.load_rows()
    return {"raw_listings": raw_listings, "all_rows": data.add_features(data.load_rows(latest_only=False)),
            "listings": data.add_features(raw_listings)}


def build_engine(listings):
    """Defterin 2.2-2.5 tabloları: her ilan iki satır (hacim, güç), kesin değerler, referanslı aralıklı ilanlar."""
    bounds = pd.concat([pd.DataFrame({"measure": measure,
                                      "model": listings["model"],
                                      "low": listings[f"{measure}_low"],
                                      "up": listings[f"{measure}_up"],
                                      "is_range": listings[f"{measure}_is_range"].fillna(False).astype(bool)})
                        for measure in MEASURES], ignore_index=True)
    bounds["is_exact"] = ~bounds["is_range"] & bounds["up"].notna()
    bounds["is_open_ended"] = bounds["is_range"] & (bounds["low"].isna() != bounds["up"].isna())
    exact = bounds[bounds["is_exact"]]
    reference = exact.groupby(["measure", "model"])["up"].median().rename("reference").reset_index()
    ranged = bounds[bounds["is_range"] & bounds["low"].notna() & bounds["up"].notna()]
    ranged = ranged.merge(reference, on=["measure", "model"], how="left")
    ranged = ranged[ranged["reference"].notna()].copy()
    ranged["lower"] = (ranged["low"] - ranged["reference"]).abs()
    ranged["mid"] = ((ranged["low"] + ranged["up"]) / 2 - ranged["reference"]).abs()
    ranged["upper"] = (ranged["up"] - ranged["reference"]).abs()
    width = ranged["up"] - ranged["low"]
    ranged["position"] = (ranged["reference"] - ranged["low"]) / width.where(width > 0)
    ranged["inside"] = (ranged["reference"] >= ranged["low"]) & (ranged["reference"] <= ranged["up"])
    return {"bounds": bounds, "exact": exact, "ranged": ranged}


@pytest.fixture(scope="module")
def engine(rows):
    return build_engine(rows["listings"])


def build_columns(raw_listings):
    """
    Defterin 4. bölümü: belirtilmemiş kodlu kolonlar, boş kolonlar, bloklar, kullanılan ham kolonlar, ikizler ve
    ham kolonların sınıfları.
    """
    fill_rules = json.loads(data.FILL_RULES.read_text(encoding="utf-8"))
    coded = [column for rule in fill_rules["fill"] for column in rule["columns"]]
    missing_pct = 100 * raw_listings.drop(columns=coded).isna().mean()
    missing_list = missing_pct[missing_pct > 2].round(1).sort_values(ascending=False, kind="stable")
    blocks = missing.comissing_blocks(raw_listings, list(missing_pct[missing_pct > BLOCK_RATE].index), BLOCK_DIST)
    block_of = {column: i for i, block in enumerate(blocks) for column in block}
    flag_columns = [column for column in raw_listings.columns if column.endswith(FLAG_SUFFIXES)]
    used = set()
    for feature in data.FEATURES:
        used.update(flag_columns if feature.startswith(DAMAGE_FEATURES) else FEATURE_SOURCES.get(feature, [feature]))
    twins = missing.twin_table(raw_listings, used, TWIN_BY_HAND)
    raw_columns = [column for column in raw_listings.columns if column != "id"]
    props = pd.DataFrame(index=raw_columns)
    props["missing_pct"] = 100 * raw_listings[raw_columns].isna().mean()
    props["top_value_pct"] = [round(100 * raw_listings[c].value_counts(dropna=False, normalize=True).iloc[0], 1)
                              for c in raw_columns]
    conditions = [props.index.isin(used), props.index == "price", props.index.isin(IDENTITY),
                  props.index.isin(DERIVED), props.index.isin(twins["dropped"]), props["top_value_pct"] >= 99.0,
                  props["missing_pct"] > 40, props.index.isin(list(block_of))]
    props["class"] = np.select(conditions, CLASSES[:-1], default="not_added")
    return {"coded": coded, "missing_list": missing_list, "blocks": blocks, "flag_columns": flag_columns,
            "used": used, "twins": twins, "raw_columns": raw_columns,
            "columns_of": {k: list(props.index[props["class"] == k]) for k in CLASSES}}


@pytest.fixture(scope="module")
def columns(rows):
    return build_columns(rows["raw_listings"])


@pytest.mark.data
def test_snapshots_features_and_single_panels(rows):
    all_rows, listings = rows["all_rows"], rows["listings"]
    snapshot_table = pd.DataFrame({"rows": all_rows["snap"].value_counts(),
                                   "listings_last_seen": listings["snap"].value_counts()}).sort_index()
    assert snapshot_table["rows"].max() < 1.15 * snapshot_table["rows"].min()        # Kurulum: benzer sayıda satır
    first, last = snapshot_table.iloc[0], snapshot_table.iloc[-1]
    assert last["listings_last_seen"] == last["rows"]                                 # son taramanın satırları ilan
    assert first["listings_last_seen"] < 0.5 * first["rows"]                          # ilk taramanınkilerin çoğu değil
    n_values = listings[data.FEATURES].nunique()                                      # tahmin modelinin kolonları
    assert set(data.TEXT) == {"model", "series"} and n_values["model"] > 10 * n_values["series"]
    panels = json.loads(data.DAMAGE_MAPPINGS.read_text(encoding="utf-8"))["panels"]
    counts = [column for column in data.NUM if column.startswith(("door_", "fender_", "bumper_"))]
    flags = [column for column in rows["raw_listings"].columns if column.endswith(FLAG_SUFFIXES)]
    assert len(data.SINGLE_PANELS) == 3 and len(counts) == 9 and "is_heavy_damaged" in data.NUM
    assert len(flags) == 3 * len(panels)                                              # Özet 5: 39 bayrak, 13 parça
    state_counts = pd.DataFrame({c: listings[c].value_counts() for c in data.SINGLE_PANELS}).fillna(0)
    treated = state_counts.drop("original")                                           # tek parçaların durumu
    assert treated["roof_state"].sum() < 0.02 * len(listings)                         # tavan neredeyse hiç
    assert treated.sum().idxmax() == "hood_state"                                     # kaput en sık işlem gören
    for state in ["painted", "changed"]:
        assert state_counts.at[state, "hood_state"] > 1.5 * state_counts.loc[state, ["roof_state", "trunk_state"]].max()


@pytest.mark.data
def test_rows_listings_and_price_changes(rows):
    all_rows, listings = rows["all_rows"], rows["listings"]
    per_ad = all_rows.sort_values(["ad_id", "search_date"]).groupby("ad_id").agg(
        n_snapshots=("search_date", "nunique"), n_prices=("price", "nunique"),
        first_price=("price", "first"), last_price=("price", "last"))
    extra_from_other_scans = int((per_ad["n_snapshots"] - 1).sum())                   # 1.1
    assert extra_from_other_scans == len(all_rows) - len(listings)
    seen_again = per_ad["n_snapshots"] > 1                                            # 1.2
    price_changed = seen_again & (per_ad["n_prices"] > 1)
    price_cut = seen_again & (per_ad["last_price"] < per_ad["first_price"])
    price_rise = seen_again & (per_ad["last_price"] > per_ad["first_price"])
    price_returned = price_changed & ~price_cut & ~price_rise
    n_seen, n_changed, n_cut, n_rise, n_returned = (
        int(mask.sum()) for mask in (seen_again, price_changed, price_cut, price_rise, price_returned))
    assert n_seen > 0.2 * len(listings)                                               # önemli bir kısmı
    assert 0.1 * n_seen < n_changed < n_seen                                          # bunların bir bölümü
    assert n_cut > 1.2 * n_rise                                                       # indirim zamdan sık
    assert n_returned < 0.03 * n_changed                                              # ilk fiyatına dönen çok az


@pytest.mark.data
def test_plate_coverage(rows):
    plate_rows = data.query("SELECT ad_id, gb_plate_origin FROM car_listings WHERE price > 0")   # 1.3
    plate_rows["kind"] = cleaning.plate_kind(plate_rows["gb_plate_origin"])
    tr_share = float((plate_rows["kind"] == "tr").mean())
    assert tr_share > 0.99                                                            # neredeyse hepsi TR
    plate_rows["is_tr"] = plate_rows["kind"] == "tr"
    ad_plates = plate_rows.groupby("ad_id")["is_tr"].agg(has_tr="any", all_tr="all")
    dropped = ~ad_plates["has_tr"]
    dropped_rows = plate_rows[plate_rows["ad_id"].isin(ad_plates.index[dropped])]
    dropped_kinds = dropped_rows.groupby("ad_id")["kind"].agg(lambda kinds: "+".join(sorted(set(kinds))))
    kinds = set(dropped_kinds.tolist())
    assert kinds == {"blue", "empty"}                                                 # mavi ya da boş, ikisi birden yok
    with_empty = plate_rows.loc[plate_rows["kind"] == "empty", "ad_id"].unique()
    n_with_empty, n_later_tr = len(with_empty), int(ad_plates.loc[with_empty, "has_tr"].sum())
    assert 0 < n_later_tr < n_with_empty                                              # bir kısmı başka taramada TR
    n_dropped_in_listings = int(rows["listings"]["ad_id"].isin(ad_plates.index[dropped]).sum())
    assert n_dropped_in_listings == 0                                                 # Özet 1: tümden dışarıda


@pytest.mark.data
def test_collection_filter_footprint(rows):
    listings = rows["listings"]                                                       # 1.4
    config = json.loads(data.COLLECTION_CONFIG.read_text(encoding="utf-8"))
    brand_ranges = [config["brands"].get(brand, config["brands"]["DEFAULT"]) for brand in config["selected_brands"]]
    price_max, min_year = max(r["max"] for r in brand_ranges), config["listing_query"]["min_year"]
    price = listings["price"]
    at_cap, near_cap = int((price == price_max).sum()), int((price >= 0.99 * price_max).sum())
    assert price.max() == price_max and near_cap > at_cap > 0                         # sağdan kesik
    year_counts = listings["gb_year"].value_counts()
    assert listings["gb_year"].min() == min_year
    assert year_counts[min_year] > 0.5 * year_counts[min_year + 1]                    # yaş sınıra dayanıyor
    assert listings["vehicle_age"].max() == listings["search_date"].max().year - min_year
    suv = int((listings["kb_body_type"] == "SUV").sum())
    assert 0 < suv < 0.001 * len(listings)                                            # yalnız birkaç SUV


@pytest.mark.data
def test_engine_rule_in_the_data(rows, engine):
    listings, raw_listings, bounds = rows["listings"], rows["raw_listings"], engine["bounds"]
    differs = {}                                                                      # 2.1
    for measure in MEASURES:
        rule_value, db_value = listings[f"{measure}_val"], raw_listings[f"{measure}_val"]
        differs[measure] = (rule_value != db_value) & rule_value.notna() & db_value.notna()
    assert differs["power_hp"].sum() == 0                                             # güçte aynı
    has_cc_range = listings["engine_cc_is_range"].fillna(False).astype(bool)
    two_bounds = listings["engine_cc_low"].notna() & listings["engine_cc_up"].notna()
    assert differs["engine_cc"].sum() > 0 and differs["engine_cc"].equals(has_cc_range & two_bounds)
    has_up = listings["engine_cc_up"].notna()                                         # Özet 4: hacim üst, güç ortalama
    assert (listings.loc[has_up, "engine_cc_val"] == listings.loc[has_up, "engine_cc_up"]).all()
    hp_low, hp_up = listings["power_hp_low"], listings["power_hp_up"]
    both = hp_low.notna() & hp_up.notna()
    assert (listings.loc[both, "power_hp_val"] == (hp_low[both] + hp_up[both]) / 2).all()
    split_counts = bounds.groupby("measure")[["is_exact", "is_range", "is_open_ended"]].sum()   # 2.2
    assert (split_counts["is_range"] > 0.15 * len(listings)).all()                    # kayda değer bir kısmı aralıklı
    assert (split_counts["is_open_ended"] < 0.02 * split_counts["is_range"]).all()    # açık uçlu az
    for measure in MEASURES:
        low, up = listings[f"{measure}_low"], listings[f"{measure}_up"]
        open_ended = listings[f"{measure}_is_range"].fillna(False).astype(bool) & (low.isna() != up.isna())
        assert (listings.loc[open_ended, f"{measure}_val"] == low.fillna(up)[open_ended]).all()   # bilinen sınır


@pytest.mark.data
def test_candidate_distances_and_positions(engine):
    ranged = engine["ranged"]
    median_gaps = ranged.groupby("measure")[CANDIDATES].median()                      # 2.4
    cc, hp = median_gaps.loc["engine_cc"], median_gaps.loc["power_hp"]
    assert cc["upper"] < 0.25 * min(cc["mid"], cc["lower"])                           # hacimde üst sınır çok yakın
    assert hp["mid"] < hp["upper"] < hp["lower"]                                      # güçte orta, sonra üst ve alt
    assert (median_gaps.idxmin(axis=1) == pd.Series(CHOSEN)).all()                    # seçilen = en yakın
    position = ranged.groupby("measure")["position"].quantile([0.25, 0.5, 0.75]).unstack()   # 2.5
    outside = 100 - 100 * ranged.groupby("measure")["inside"].mean()
    assert position.at["engine_cc", 0.5] > 0.95 and position.at["engine_cc", 0.25] > 0.75   # üst uçta
    assert outside["engine_cc"] < 5                                                   # çok büyük kısmında içeride
    spread = position[0.75] - position[0.25]
    assert spread["power_hp"] > 0.3 and spread["power_hp"] > 2 * spread["engine_cc"]   # güçte konum dağınık
    assert outside["power_hp"] > 3 * outside["engine_cc"]                             # dışarısı daha sık


@pytest.mark.data
def test_unspecified_panels(rows):
    listings, raw_listings = rows["listings"], rows["raw_listings"]
    maps = json.loads(data.DAMAGE_MAPPINGS.read_text(encoding="utf-8"))
    status_map, status_columns = maps["statuses"], list(maps["panels"].values())
    unspecified = status_map["Belirtilmemiş"]
    panel_answers = {}
    for column in status_columns:
        prefix = cleaning.flag_prefix(column)
        flags = [f"{prefix}_{suffix}" for suffix in cleaning.FLAG_OF_ANSWER.values()]
        changed = raw_listings[f"{prefix}_degisen"].fillna(0) == 1
        painted = raw_listings[f"{prefix}_boyali"].fillna(0) == 1
        local = raw_listings[f"{prefix}_lokal"].fillna(0) == 1
        all_empty = raw_listings[flags].isna().all(axis=1)
        panel_answers[column] = np.select(
            [changed, painted, local, all_empty],
            [status_map["Değişmiş"], status_map["Boyalı"], status_map["Lokal boyalı"], unspecified],
            default=status_map["Orjinal"],
        )
    answers = pd.DataFrame(panel_answers, index=raw_listings.index)                  # 3
    order = list(answers.stack().value_counts().index)
    assert order[:2] == ["original", unspecified]                                     # orijinalden sonra en sık
    unspecified_per_listing = (answers == unspecified).sum(axis=1)
    per_listing_counts = unspecified_per_listing.value_counts().sort_index()
    n_panels = len(status_columns)
    assert per_listing_counts[0] > 0.5 * len(listings)                                # çoğunda hiç yok
    assert set(per_listing_counts.nlargest(2).index) == {0, n_panels}                 # iki uçlu
    between = per_listing_counts.drop([0, n_panels])
    assert between[between.index > n_panels / 2].sum() > 0.5 * between.sum()         # aradakilerde çoğu belirtilmemiş
    state_of = {part: column for column, part in data.SINGLE_PANELS.items()}         # Özet 3: belirtilmemiş = yok
    for column in status_columns:
        prefix = cleaning.flag_prefix(column)
        if prefix in state_of:
            assert (listings.loc[answers[column] == unspecified, state_of[prefix]] == "original").all(), column
    counts = [c for c in data.NUM if c.startswith(("door_", "fender_", "bumper_"))]
    assert (listings.loc[unspecified_per_listing == n_panels, counts] == 0).all().all()
    assert (listings.loc[raw_listings["is_heavy_damaged"].isna(), "is_heavy_damaged"] == 0).all()


@pytest.mark.data
def test_coded_unknowns(rows, columns):
    coded = columns["coded"]                                                          # 4.1
    coded_pct = (100 * rows["raw_listings"][coded].isna().mean()).round(1)
    panel_flags = [column for column in coded if column.endswith(FLAG_SUFFIXES)]
    counters = [column for column in coded if column.startswith("count_")]
    assert coded_pct["is_heavy_damaged"] > 50 and coded_pct["kb_is_heavy_damaged"] > 50   # çoğunda belirtilmemiş
    assert 0 < coded_pct[panel_flags].min() and coded_pct[panel_flags].max() < 25     # her parçada küçük bir kısım
    assert coded_pct["gb_is_first_owner"] < 1 and coded_pct[counters].max() < 1      # neredeyse hiç boş değil


@pytest.mark.data
def test_where_raw_columns_go(columns):
    columns_of, flag_columns = columns["columns_of"], columns["flag_columns"]         # 4.5
    n = pd.Series({k: len(v) for k, v in columns_of.items()})
    assert 0.35 < n["model"] / len(columns["raw_columns"]) < 0.6                      # yaklaşık yarısı
    assert sum(column in flag_columns for column in columns_of["model"]) > n["model"] / 2   # çoğu parça bayrağı
    rest = n.drop(["model", "target", "block", "twin", "derived", "identity"])
    assert n["block"] > n["twin"] > n["derived"] > n["identity"] > rest.max()         # atılanların sırası
    assert set(columns_of["not_added"]) == {"kb_color", "kb_seller_type", "kb_trade_available", "gb_warranty_status"}


@pytest.mark.data
def test_feature_missingness(rows):
    listings, raw_listings = rows["listings"], rows["raw_listings"]                   # 4.6
    missing_share = pd.Series({
        column: (listings[column].isna() if column in data.NUM else listings[column] == "missing").mean()
        for column in data.FEATURES})
    assert set(missing_share.index[missing_share > 0]) == {"kb_drivetrain", "power_hp_val", "engine_cc_val",
                                                           "kb_body_type"}
    assert missing_share.max() < 0.03                                                 # hepsinde küçük
    for column in data.TEXT + data.CAT:                                               # Özet 6: ayrı bir kategori
        if column in raw_listings.columns:
            assert ((listings[column] == "missing") == raw_listings[column].isna()).all(), column
