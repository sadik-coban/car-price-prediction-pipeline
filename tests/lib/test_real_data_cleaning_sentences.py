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
  - 1.5 ve Özet 2: katı ve gevşek tanım çok az, fiyat hariç tanım çok daha fazla tekrar buluyor; tekrarlar
    ayıklanmadı; km büyük çoğunlukta yuvarlak; yuvarlak olmayan km'de fiyat hariç tekrar düşüyor ama katı tanımın çok
    üstünde kalıyor.
  - 2.1-2.2 ve Özet 4: güçte kural veritabanıyla aynı; hacimde tam olarak iki sınırlı aralıklarda değişiyor; iki ölçüde
    de kayda değer bir kısım aralıklı; açık uçlu az ve orada bilinen sınır kullanılıyor.
  - 2.4-2.5: hacimde üst sınır öteki iki adaydan çok yakın; güçte orta nokta, sonra üst, sonra alt sınır; seçilen aday
    en yakın aday; hacimde konum üst uçta ve referans çoğunlukla içeride; güçte konum dağınık ve dışarısı daha sık.
  - 2.6-2.7: hacimde her büyük aralıkta üst sınır; güçte orta nokta, üst sınır, alt sınır sırası ve tek beraberlik;
    örnekte hacmin en sık kesin değeri üst sınırın birkaç cc altında; güçte dışarıdakilerin çoğunda birden çok kesin
    değer.
  - 2.8: hacimde basamak az ve değerlerin yayılımına göre geniş, kesin değerler basamağın üst ucunda; güçte basamak
    sık ve dar, kesin değerler basamağın içine yayılıyor.
  - 3.4 ve Özet 3: belirtilmemiş, orijinalden sonra en sık cevap; ilan başına dağılım iki uçlu (0 ve 13); aradakilerin
    çoğunda parçaların çoğu belirtilmemiş; belirtilmemiş tek parça orijinal, hepsi belirtilmemiş ilanda hasar sayıları
    0, boş ağır hasar kaydı 0.
  - 4.1: ağır hasar kaydı çoğunlukla belirtilmemiş; parça bayrakları her parçada küçük bir kısımda; ilk sahip ve hasar
    sayaçları neredeyse hiç boş değil.
  - 4.2-4.3: aynı boş payında çok kolon; boş kolonların çoğu birkaç blokta, bloklar neredeyse hep birlikte boş; %2'den
    fazla boş hiçbir kolon tahmin modelinde değil; bloğun boşluğu aynı araç modeli, model yılı ve motordaki ilanlarda
    ortak, seyrek görülen varyantlarda daha sık, ama en yaygın araç modellerinde de var (defter bu cümlenin tablosunu
    göstermiyor, dayanağı bu test; eski "standart araç modelleri eşleşir, niş varyantlar eşleşmez" cümlesi veriyle
    uyuşmuyordu, 2026-11-29'da düzeltildi).
  - 4.4: hasar dışındaki özniteliklerin çoğu doğrudan bir ham kolon; çiftlerin çoğunda iki sekme birebir aynı; çekişte
    genel bakış çoğunlukla boş, kısa bilgi dolu; kasa tipinde genel bakış kısa bilginin kategorilerini bölüyor ve çok
    daha fazla değer taşıyor; renk, araç durumu, takas ve satıcı türünde hiçbir taraf tahmin modelinde değil.
  - 4.5: ham kolonların yaklaşık yarısı tahmin modelinde, çoğu parça bayrağı; atılanların sırası blok, ikiz,
    türetilmiş, kimlik; hiçbir kurala uymayanlar renk, satıcı tipi, takas ve garanti.
  - 4.6 ve Özet 6: boşluk yalnız çekiş, güç, hacim ve kasa tipinde ve küçük; kategorik "missing" tam olarak ham boşluk.
İlan numaraları yalnız eşleştirmede kullanılır; her sayım sayıya çevrilip öyle karşılaştırılır, böylece düşen bir
test ilan numarası basmaz.
"""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

from lib import cleaning, data, missing

STRICT_KEY = ["price", "gb_mileage", "gb_year", "brand", "series", "model", "kb_fuel",
              "is_heavy_damaged", "count_painted", "count_changed", "power_hp_up", "engine_cc_up"]
LOOSE_KEY = ["price", "gb_mileage", "gb_year", "model"]
NO_PRICE_KEY = [column for column in STRICT_KEY if column != "price"]
MEASURES = ["engine_cc", "power_hp"]
CANDIDATES = ["lower", "mid", "upper"]
CHOSEN = {"engine_cc": "upper", "power_hp": "mid"}
MIN_BUCKET_N = 100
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
SPEC = ["model", "gb_year", "engine_cc_up", "power_hp_up"]          # 4.3: varyant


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
    blocks = missing.comissing_blocks(raw_listings, list(missing_list[missing_list > BLOCK_RATE].index), BLOCK_DIST)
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


def closest_candidates(ranged):
    """Defterin 2.6'daki tablosu: en az MIN_BUCKET_N ilanlı her aralıkta medyan uzaklığı en küçük aday(lar)."""
    bucket_medians = ranged.groupby(["measure", "low", "up"]).agg(
        n=("lower", "size"), lower=("lower", "median"), mid=("mid", "median"), upper=("upper", "median"))
    big_buckets = bucket_medians[bucket_medians["n"] >= MIN_BUCKET_N].copy()
    closest = []
    for _, row in big_buckets.iterrows():
        best = row[CANDIDATES].min()
        closest.append("+".join(c for c in CANDIDATES if row[c] == best))
    big_buckets["closest"] = closest
    return big_buckets


def positions_in_steps(part):
    """
    2.8: bir ölçünün (alt, üst) çiftlerinden (defterin `pairs` tablosu) kesin değerlerin, onları içine alan aralık
    basamağındaki konumu (0 alt, 1 üst sınır) ve basamak genişliğinin kesin değerlerin %5-%95 yayılımına oranı; ilan
    ağırlıklı.
    """
    steps = part[part["is_range"]].sort_values("low")
    exact = part[~part["is_range"]]
    values = np.repeat(exact["up"].to_numpy(), exact["n"].to_numpy())
    step_low, step_up = steps["low"].to_numpy(), steps["up"].to_numpy()
    i = np.searchsorted(step_low, values, side="right") - 1
    low, up = step_low[i.clip(0)], step_up[i.clip(0)]
    inside = (i >= 0) & (values <= up)
    widths = np.repeat(step_up - step_low, steps["n"].to_numpy())
    spread = np.percentile(values, 95) - np.percentile(values, 5)
    return (values[inside] - low[inside]) / (up[inside] - low[inside]), widths.mean() / spread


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
def test_content_duplicates(rows):
    listings = rows["listings"]                                                       # 1.5
    extra = {name: int(listings.duplicated(subset=key).sum())
             for name, key in [("strict", STRICT_KEY), ("loose", LOOSE_KEY), ("no_price", NO_PRICE_KEY)]}
    pct = {name: 100 * n / len(listings) for name, n in extra.items()}
    assert extra["strict"] > 0                                                        # Özet 2: ölçüldü, ayıklanmadı
    assert max(pct["strict"], pct["loose"]) < 1.5                                     # katı ve gevşek: çok az
    assert pct["no_price"] > 3 * max(pct["strict"], pct["loose"])                     # fiyat hariç: çok daha fazla
    round_km = listings["gb_mileage"] % 1000 == 0
    assert round_km.mean() > 0.75                                                     # büyük çoğunlukta yuvarlak
    non_round = listings[~round_km]
    non_round_no_price = 100 * non_round.duplicated(subset=NO_PRICE_KEY).mean()
    non_round_strict = 100 * non_round.duplicated(subset=STRICT_KEY).mean()
    assert non_round_no_price < pct["no_price"]                                       # bir kısmı tesadüf olabilir
    assert non_round_no_price > 2 * non_round_strict                                  # ama fazla satır kalıyor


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
def test_buckets_example_and_outside_references(engine):
    exact, ranged = engine["exact"], engine["ranged"]
    big_buckets = closest_candidates(ranged)                                          # 2.6
    assert (big_buckets.loc["engine_cc", "closest"] == "upper").all()                 # hacimde hep üst sınır
    hp_closest = list(big_buckets.loc["power_hp", "closest"].sort_index())            # güç düzeyi sırasında
    runs = [key for key, _ in itertools.groupby(c.split("+")[0] for c in hp_closest)]
    assert runs == ["mid", "upper", "lower"]                                          # orta, üst, sonra alt
    assert hp_closest.count("lower+mid") == 1 and all("+" not in c or c == "lower+mid" for c in hp_closest)
    part = ranged[ranged["measure"] == "engine_cc"]                                   # 2.7
    sizes = part.groupby(["low", "up"]).size().sort_values(ascending=False)
    low, up = sizes.index[0]
    models_in_range = part.loc[(part["low"] == low) & (part["up"] == up), "model"].unique()
    cc_exact = exact[exact["measure"] == "engine_cc"]
    cc_value = cc_exact.loc[cc_exact["model"].isin(models_in_range), "up"].value_counts().index[0]
    assert 0 < up - cc_value < 10                                                     # etiketin birkaç cc altında
    n_exact_values = exact.groupby(["measure", "model"])["up"].nunique().rename("n_exact_values").reset_index()
    outside = ranged[~ranged["inside"]].merge(n_exact_values, on=["measure", "model"], how="left")
    multi_pct = 100 * (outside["n_exact_values"] > 1).groupby(outside["measure"]).mean()
    assert multi_pct["power_hp"] > 80                                                 # güçte çok büyük kısmı


@pytest.mark.data
def test_site_value_grid(engine):
    pairs = (engine["bounds"].dropna(subset=["low", "up"]).groupby(["measure", "is_range", "low", "up"]).size()
             .rename("n").reset_index())                                              # 2.8
    steps = pairs[pairs["is_range"]].groupby("measure").size()
    assert steps["engine_cc"] < steps["power_hp"]                                     # hacimde az, güçte sık basamak
    cc_position, cc_width = positions_in_steps(pairs[pairs["measure"] == "engine_cc"])
    hp_position, hp_width = positions_in_steps(pairs[pairs["measure"] == "power_hp"])
    assert cc_width > 1.3 * hp_width                                                  # hacimde geniş, güçte dar
    assert np.median(cc_position) > 0.9                                               # kesin hacim üst uca yakın
    assert np.percentile(hp_position, 75) - np.percentile(hp_position, 25) > 0.3      # kesin güç içeride yayılıyor


@pytest.mark.data
def test_unspecified_panels(rows):
    listings, raw_listings = rows["listings"], rows["raw_listings"]
    maps = json.loads(data.DAMAGE_MAPPINGS.read_text(encoding="utf-8"))
    status_map, status_columns = maps["statuses"], list(maps["panels"].values())
    unspecified = status_map["Belirtilmemiş"]
    damage = cleaning.read_damage_lists(maps["panels"], status_map)
    damage_unique = damage[~damage.duplicated(["ad_id", "snap"], keep=False)]
    matched = listings.merge(damage_unique, on=["ad_id", "snap"], how="inner", validate="one_to_one")
    answers = matched[status_columns]                                                 # 3.4
    order = list(answers.stack().value_counts().index)
    assert order[:2] == ["original", unspecified]                                     # orijinalden sonra en sık
    unspecified_per_listing = (answers == unspecified).sum(axis=1)
    per_listing_counts = unspecified_per_listing.value_counts().sort_index()
    n_panels = len(status_columns)
    assert per_listing_counts[0] > 0.5 * len(matched)                                 # çoğunda hiç yok
    assert set(per_listing_counts.nlargest(2).index) == {0, n_panels}                 # iki uçlu
    between = per_listing_counts.drop([0, n_panels])
    assert between[between.index > n_panels / 2].sum() > 0.5 * between.sum()         # aradakilerde çoğu belirtilmemiş
    state_of = {part: column for column, part in data.SINGLE_PANELS.items()}         # Özet 3: belirtilmemiş = yok
    for column in status_columns:
        prefix = cleaning.flag_prefix(column)
        if prefix in state_of:
            assert (matched.loc[matched[column] == unspecified, state_of[prefix]] == "original").all(), column
    counts = [c for c in data.NUM if c.startswith(("door_", "fender_", "bumper_"))]
    assert (matched.loc[unspecified_per_listing == n_panels, counts] == 0).all().all()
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
def test_missing_columns_and_blocks(rows, columns):
    raw_listings, missing_list, blocks = rows["raw_listings"], columns["missing_list"], columns["blocks"]
    assert missing_list.value_counts().max() >= 8                                     # 4.3: aynı boş payında çok kolon
    in_blocks = sum(len(block) for block in blocks)
    assert 2 <= len(blocks) <= 6 and in_blocks > 0.5 * len(missing_list)              # çoğu birkaç blokta
    assert min(missing.co_missing_share(raw_listings, block) for block in blocks) > 0.95   # neredeyse hep birlikte
    assert not set(missing_list.index) & columns["used"]                              # hepsi atıldı (4.5'te sınıfı)
    model_n = raw_listings["model"].map(raw_listings["model"].value_counts())
    for block in blocks:                                                              # katalog eşleşmesi
        empty = raw_listings[block].isna().all(axis=1)
        cell = empty.groupby([raw_listings[c] for c in SPEC], dropna=False)
        share, size = cell.transform("mean"), cell.transform("size")
        uniform = (share == 0) | (share == 1)
        assert uniform[size >= 5].mean() > 0.95                                       # aynı varyantta ortak
        assert empty[size == 1].mean() > 2 * empty[size >= 100].mean()                # seyrek varyantta daha sık
        assert empty[model_n > 500].mean() > 0.2                                      # yaygın araç modelinde de var


@pytest.mark.data
def test_twins(rows, columns):
    raw_listings, twins = rows["raw_listings"], columns["twins"]                      # 4.4
    direct = [f for f in data.FEATURES if not f.startswith(DAMAGE_FEATURES) and f not in FEATURE_SOURCES]
    non_damage = [f for f in data.FEATURES if not f.startswith(DAMAGE_FEATURES)]
    assert set(direct) <= set(raw_listings.columns) and len(direct) > len(non_damage) / 2   # hasar dışında çoğu
    assert (twins["same_pct"] >= 99.9).sum() > len(twins) / 2                         # çoğunda birebir aynı
    twin = twins.set_index("kb")
    assert twin.at["kb_drivetrain", "gb_missing_pct"] > 50 and twin.at["kb_drivetrain", "kb_missing_pct"] < 5
    assert twin.at["kb_body_type", "same_pct"] < 99.9                                 # kasa tipi: her ilanda aynı değil
    assert twin.at["kb_body_type", "gb_unique"] > 2 * twin.at["kb_body_type", "kb_unique"]
    body = raw_listings[["kb_body_type", "gb_body_type"]].dropna()
    assert (body.groupby("gb_body_type")["kb_body_type"].nunique() == 1).all()       # gb, kb'nin kategorilerini bölüyor
    neither = set(twins.loc[twins["kept"].isna(), "kb"])
    assert neither == {"kb_color", "kb_condition", "kb_trade_available", "kb_seller_type"}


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
