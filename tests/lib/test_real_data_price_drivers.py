"""
test_real_data_price_drivers.py
2. defterin metnindeki nitel cümleler, gerçek veride (data işareti). Hesaplar defterdeki hücrelerle aynı (aynı lib
çağrıları, formüller, kovalar, tohum ve sabitler); hedonik regresyonlar modülde bir kez kurulur. Defterin başlık
sayıları (tests/baselines/) tek tek sayıları korur; bu testler tabloların okunuşunu korur: sıra, yön, "aralık sıfırı
dışlıyor / içeriyor" ve "yakın / uzak".
  - 1.1: araç modeli seriyi, markayı ve segmenti neredeyse tamamen belirliyor, tersi değil; seri araç modelini ancak
    kısmen; marka araç modelinden ve seriden tamamen okunuyor, her seri tek markalı; segment seriden neredeyse tamamen
    ama tam değil; kasa tipi, çekiş, yakıt ve vitesin büyük kısmı araç modelinden, tabanları küçük; tavan, kaput ve
    bagaj kimlik kolonlarıyla neredeyse hiç bağlı değil, araç modeliyle bağlarının önemli bir kısmı taban.
  - 1.2: 0.5'i aşan çiftler yaş-km, güç-hacim ve kapı boyalı-çamurluk boyalı, üçü de artı; kapısı boyalı ilanın
    çamurluğu çoğunlukla boyalı; yaş ve km boyalı ve değişen parça sayılarıyla zayıf ama artı ilişkili.
  - 2.1: ilanların neredeyse hepsi segmentini seri eşlemesinden alıyor; birden çok segmente yayılan seriler performans
    aileleri, M Serisi C'de de E'de de; araç modeli adı tablosunun ilanları spor araç.
  - 2.2: sitenin segmenti ilanların bir kısmında boş; "G" ilanları tek seriden, neredeyse hepsi MPV ve serilerinin
    segmentini alıyor; ayrılanların yarıdan fazlası G, kalanı sitenin E ya da F'sinden bir alt segmente ya da spor
    sınıfına; ayrışma ilanların küçük bir kısmında.
  - 2.3: yalnız performans aileleri birden çok hücrede; B dışında her segmentin en pahalı hücresi bir performans
    ailesinin; segment içinde seriler arasında belirgin fiyat farkı; performans ailelerinin tek ilanlı hücreleri var
    ve en pahalı hücrelerin bir kısmı tek ilan.
  - 3: fiyat sağa çarpık, pahalı uç uzun; son kova toplama tavanında bitiyor; log fiyat simetriğe yakın, medyanın iki
    yanı birbirine yakın.
  - 4.1: segment sırası B … E, S, F; kasa tipinde 3 kapılı hatchback en ucuz, coupe en pahalı; kasa tipi verilmemiş
    grubun medyanı yüksek ve grup birçok araç modelinden; aynı araç modeli adı farklı kasa tiplerinde de görülüyor.
  - 4.2: medyan fiyat yaşla ve km ile düzenli düşüyor; ortalama çoğu noktada medyanın üstünde.
  - 4.3: BMW'nin medyanı Audi'ninkinden biraz yüksek, Cliff's delta sıfıra çok yakın.
  - 4.4: silhouette bütün k'larda düşük, k'lar arasındaki farklar küçük.
  - 5.3: R² merdiveninin sırası; ortak kısım üç parçanın en büyüğü ve kat dışı R²'nin yarısından fazlası; örneklem
    içi ile kat dışı R² arasındaki fark en çok yalnız araç modelinin adında.
  - 5.4: grup içi dönüşüm kuklalarla aynı katsayıları ve R²'yi veriyor; kimlik bileşeninin katsayısı iki sütunun
    farkı; yaş, km, ağır hasar, boyalı ve değişen parça üç sütunda eksi ve aralıkları dar; birkaç terimin farkı sıfırı
    dışlıyor, bunlardan en belirgin değişen ikisi km ve +100 hp; km kimliksiz zayıf ve kimlik bileşeniyle ilişkisi
    artı; +100 hp'nin kimliksiz etkisinin yarıdan fazlası segment kontrolünde gidiyor; yaş, boyalı ve değişen parçada
    fark küçük; +1 litre'nin farkı örnekleme hatasının içinde; +100 hp'nin aralığı araç modeli kontrolünde belirgin
    geniş, +1 litre'ninki üç sütunda da geniş ve iki kontrollü sütunda neredeyse aynı.
  - 5.5: Breusch–Pagan reddediyor; iki adımda farkı anlamlı terimler; ilk adımda en büyük iki fark km ve +100 hp;
    ikinci adımın anlamlı farkları küçük ve yön değiştirmiyor; seriye göre kümede sıfırı içeren terimler artıyor.
  - 5.6: ortalanmış VIF'ler 10'un altında; ortalanmamışta yaş ve km terimleri çok yüksek, ortalamak bunu gideriyor ve
    tahminleri değiştirmiyor; motor VIF'leri ortalamadan etkilenmiyor.
  - 5.7: her basamak bir düşüş; en dik basamak orta yaşlarda, en yavaşı en yaşlıda ve ikisinin farkı örnekleme
    hatasından büyük; basamakların bir kısmı ikinci dereceden terimin aralığının dışında.
  - 5.8: tek boyalı parça doğrusalın söylediğinden fazla, 5 ve fazlası ilk parçanın tekrarından az düşürüyor;
    sonraki boyalı parçalar ilkinden az; değişen parçada doğrusal değer 2'den 5 ve fazlasına kadar aralıkta, ilk
    parça bundan fazla düşürüyor.
  - 5.9: güç araç modellerinin yarısına yakınında değişiyor, araç modeli içindeki yayılımı küçük; motor aralıkları
    geniş; motor değeri tutarsız az sayıda ilan çıkınca +100 hp belirgin kayıyor, kayma oranın seçimine bağlı değil ve
    en uçtaki birkaç ilandan; güç ve hacim güçlü bağlı.
  - 5.10: kimlik sabitken belirtilmemiş ile yok arasındaki fark ağır hasarın yanında çok küçük; "var" iki kodlamada
    yakın, aralıkları örtüşüyor; kimliksiz belirtilmemiş biraz pahalı, kimlik girince küçülüyor.
  - Özet: maddeleri bölümlerin testlerinde; ek olarak kimlik ve durumun birlikte açıkladığı kısım büyük.
"""
import itertools
import json

import numpy as np
import pandas as pd
import patsy
import pytest
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from lib import association, cleaning, data, folds, hedonic, market, spec_rule

SEED, SHUFFLES, HIGH_CORR = 42, 10, 0.5
BIN, MIN_BODY_N = 250_000, 80
MAX_AGE, MIN_AGE_N, KM_BIN, KM_LIMIT = 25, 10, 25_000, 400_000
K_RANGE = range(2, 9)
CONDITION = "age + I(age ** 2) + km100k + I(km100k ** 2) + age:km100k + heavy_damage + painted + changed"
ENGINE = "hp100 + litre"
CONTROLS = "C(segment) + C(brand) + C(kb_fuel) + C(kb_transmission)"
TERMS = f"{CONDITION} + {ENGINE}"
TERM_NAMES = ["age", "I(age ** 2)", "km100k", "I(km100k ** 2)", "age:km100k", "heavy_damage", "painted", "changed",
              "hp100", "litre"]
AGE_KM_TERMS, ENGINE_TERMS = TERM_NAMES[:5], ["hp100", "litre"]
SIGNED_TERMS = ["age", "km100k", "heavy_damage", "painted", "changed"]     # 5.4: eksi yönde ilişkili terimler
LADDER = {"identity_segment": CONTROLS, "identity_model": "C(model)", "condition": CONDITION,
          "condition_engine": TERMS, "segment_control": f"{TERMS} + {CONTROLS}",
          "model_control": f"{TERMS} + {CONTROLS} + C(model)"}
COLUMNS = {"no_identity": (f"log_price ~ {TERMS}", None),
           "segment_control": (f"log_price ~ {TERMS} + {CONTROLS}", None),
           "model_control": (f"log_price ~ {TERMS} + {CONTROLS}", "model")}   # sütun -> (formül, emilen grup)
AGE_STEPS = [(1, 5), (5, 10), (10, 15), (15, 20)]
STEP_FORMULA = (f"log_price ~ C(age_years) + bs(km_raw, df=6) + heavy_damage + painted + changed + {ENGINE}"
                f" + {CONTROLS}")
COUNT_TOP = 5
DAMAGE_TERM = "C(damage_record, Treatment('no'))"
DAMAGE_YES, DAMAGE_UNSPECIFIED = f"{DAMAGE_TERM}[T.yes]", f"{DAMAGE_TERM}[T.unspecified]"
SPORT = "S"                                                       # spor araç segmenti
ORDER = sorted(set(data.SEGMENT_MAP.values()) - {SPORT})          # B … F, ucuzdan pahalıya beklenen sıra
PERFORMANCE = set(data.PERF_BASE)                                 # performans aileleri


@pytest.fixture(scope="module")
def run():
    """Defterin ham satırları ve ilan tablosu (Kurulum ve veri)."""
    rows_raw = data.load_rows()
    return {"rows_raw": rows_raw, "listings": data.add_features(rows_raw)}


def regression_table(listings):
    """5.1: regresyonun kolonları; gücü ya da hacmi boş ilanlar dışarıda, yaş ve km medyan araca ortalanmış."""
    reg_table = listings.copy()
    reg_table["log_price"] = np.log1p(reg_table["price"])
    reg_table["age"] = reg_table["vehicle_age"]
    reg_table["km100k"] = reg_table["gb_mileage"] / 1e5
    reg_table["heavy_damage"] = reg_table["is_heavy_damaged"]
    reg_table["painted"] = reg_table["count_painted"]
    reg_table["changed"] = reg_table["count_changed"]
    reg_table["hp100"] = reg_table["power_hp_val"] / 100
    reg_table["litre"] = reg_table["engine_cc_val"] / 1000
    reg_table = reg_table[listings["power_hp_val"].notna() & listings["engine_cc_val"].notna()]
    reg_table["age"] = reg_table["age"] - reg_table["age"].median()
    reg_table["km100k"] = reg_table["km100k"] - reg_table["km100k"].median()
    return reg_table


@pytest.fixture(scope="module")
def fitted(run):
    """5.4'ün üç sütunu: kümeli regresyonlar, R²'leri ve katsayı tabloları."""
    reg_table = regression_table(run["listings"])
    fits, r2 = {}, {}
    for name, (formula, absorb) in COLUMNS.items():
        fits[name], r2[name] = hedonic.fit_clustered(reg_table, formula, cluster="model", absorb=absorb,
                                                     tracked=TERM_NAMES)
    coefs = {name: hedonic.coefficient_table(fit, TERM_NAMES) for name, fit in fits.items()}
    return {"reg_table": reg_table, "fits": fits, "r2": r2, "coefs": coefs}


@pytest.fixture(scope="module")
def ladder(fitted):
    """5.3: altı regresyonun örneklem içi ve kat dışı R²'si; araç modeli kontrolünün kuklalı katsayıları."""
    reg_table = fitted["reg_table"]
    y = reg_table["log_price"].to_numpy()
    total_ss = ((y - y.mean()) ** 2).sum()
    cv_folds = folds.make_folds(len(reg_table))
    table, dummy_coef = {}, None
    for name, rhs in LADDER.items():
        design = patsy.dmatrix(rhs, reg_table, return_type="dataframe")
        X = design.to_numpy()
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        out_of_fold = hedonic.oof_predictions(X, y, cv_folds)
        table[name] = {"r2_in_sample": 1 - ((y - X @ beta) ** 2).sum() / total_ss,
                       "r2_out_of_fold": 1 - ((y - out_of_fold) ** 2).sum() / total_ss}
        if name == "model_control":
            dummy_coef = pd.Series(beta, index=design.columns)[TERM_NAMES]
    return {"table": pd.DataFrame.from_dict(table, orient="index"), "dummy_coef": dummy_coef}


def segment_paths(listings):
    """2.1: her ilanın segmentini çözen yol."""
    return pd.Series([data.resolve_segment(s, m)[1] for s, m in zip(listings["series"], listings["model"])],
                     index=listings.index)


def identity_link(fitted):
    """5.4'ün son tablosu: kimlik bileşeninin on terime regresyonu ve iki uç sütunun farkı (log ölçek)."""
    reg_table, model_fit, coefs = fitted["reg_table"], fitted["fits"]["model_control"], fitted["coefs"]
    term_columns = patsy.dmatrix(TERMS, reg_table, return_type="dataframe")[TERM_NAMES]
    identity_part = reg_table["log_price"] - term_columns @ model_fit.params[TERM_NAMES] - model_fit.resid
    identity_fit, _ = hedonic.fit_clustered(reg_table.assign(identity_part=identity_part),
                                            f"identity_part ~ {TERMS}", cluster="model", tracked=TERM_NAMES)
    link = hedonic.coefficient_table(identity_fit, TERM_NAMES)
    link["column_gap"] = coefs["no_identity"]["coef"] - coefs["model_control"]["coef"]
    return link


def count_effects(reg_table, linear_coefs):
    """5.8: boyalı ve değişen parça sayısı kukla olarak; doğrusal terimle ve ilk parça tekrarlansa karşılaştırma."""
    by_count = {}
    for column in ["painted", "changed"]:
        formula = f"log_price ~ C(bucket) + {TERMS.replace(f' + {column}', '')} + {CONTROLS}"
        levels = [f"C(bucket)[T.{count}]" for count in range(1, COUNT_TOP + 1)]
        bucketed = reg_table.assign(bucket=reg_table[column].clip(upper=COUNT_TOP))
        fit, _ = hedonic.fit_clustered(bucketed, formula, cluster="model", absorb="model", tracked=levels)
        table = hedonic.coefficient_table(fit, levels)[["coef", "pct", "pct_lo", "pct_hi"]].set_axis(
            range(1, COUNT_TOP + 1))
        table["linear"] = 100 * ((1 + linear_coefs.loc[column, "pct"] / 100) ** table.index - 1)
        table["first_repeated"] = 100 * ((1 + table.loc[1, "pct"] / 100) ** table.index - 1)
        by_count[column] = table
    return by_count


@pytest.mark.data
def test_identity_columns_determine_each_other(run):
    listings = run["listings"]                                            # 1.1
    categorical = data.CAT + data.TEXT
    theils = pd.DataFrame([[association.theils_u(listings[a], listings[b]) for b in categorical]
                           for a in categorical], index=categorical, columns=categorical)
    rng = np.random.default_rng(SEED)
    shuffled_models = [pd.Series(listings["model"].to_numpy()[rng.permutation(len(listings))], index=listings.index)
                       for _ in range(SHUFFLES)]
    floor = pd.Series([np.mean([association.theils_u(listings[a], shuffled) for shuffled in shuffled_models])
                       for a in categorical], index=categorical)
    for column in ["series", "brand", "segment"]:
        assert theils.at[column, "model"] > 0.98                          # araç modeli neredeyse tamamen belirliyor
        assert theils.at["model", column] < 0.5 * theils.at[column, "model"]          # tersi değil
    assert 0.2 < theils.at["model", "series"] < 0.6                       # seri araç modelini ancak kısmen
    assert theils.at["brand", "model"] == pytest.approx(1) and theils.at["brand", "series"] == pytest.approx(1)
    assert listings.groupby("series")["brand"].nunique().max() == 1      # her seri tek markanın
    assert 0.98 < theils.at["segment", "series"] < 1 - 1e-6               # neredeyse tamamen ama tam değil
    for column in ["kb_body_type", "kb_drivetrain", "kb_fuel", "kb_transmission"]:
        assert theils.at[column, "model"] > 0.6 and floor[column] < 0.1 * theils.at[column, "model"]
    states = ["roof_state", "hood_state", "trunk_state"]
    identity = ["brand", "kb_body_type", "kb_drivetrain", "segment", "kb_transmission", "kb_fuel", "series"]
    assert max(max(theils.at[s, c], theils.at[c, s]) for s in states for c in identity) < 0.05
    assert (floor[states] > 0.3 * theils.loc[states, "model"]).all()     # bağın önemli bir kısmı taban


@pytest.mark.data
def test_strong_numeric_pairs_are_the_expected_ones(run):
    listings = run["listings"]                                            # 1.2
    spearman = listings[data.NUM].corr(method="spearman")
    high = {(a, b) for a, b in itertools.combinations(data.NUM, 2) if abs(spearman.loc[a, b]) > HIGH_CORR}
    assert high == {("vehicle_age", "gb_mileage"), ("power_hp_val", "engine_cc_val"),
                    ("door_painted", "fender_painted")}
    assert all(spearman.loc[a, b] > 0 for a, b in high)
    door, fender = listings["door_painted"], listings["fender_painted"]
    assert (fender[door > 0] > 0).mean() > 0.6                           # çamurlukları da çoğunlukla boyalı
    parts = [f"{panel}_{kind}" for panel in ["door", "fender", "bumper"] for kind in ["changed", "painted"]]
    block = spearman.loc[["vehicle_age", "gb_mileage"], parts]
    assert (block > 0).all().all() and (block < HIGH_CORR).all().all()  # zayıf ama artı


@pytest.mark.data
def test_segment_comes_from_the_series(run):
    listings = run["listings"]
    path = segment_paths(listings)                                        # 2.1
    assert (path == "series_map").mean() > 0.98
    per_series = listings.groupby("series")["segment"].nunique()
    spread = set(per_series.index[per_series > 1])
    assert spread and spread <= PERFORMANCE
    assert {"C", "E"} <= set(listings.loc[listings["series"] == "M Serisi", "segment"])
    assert set(listings.loc[path == "model_table", "segment"]) == {SPORT}
    raw_segment = cleaning.raw_segment(listings["gb_segment"])            # 2.2
    known = raw_segment.notna()
    assert 0 < known.mean() < 1                                           # ilanların bir kısmında boş
    g = raw_segment == "G"
    assert listings.loc[g, "series"].nunique() == 1 and (listings.loc[g, "kb_body_type"] == "MPV").mean() > 0.95
    assert (path[g] == "series_map").all()                                # serilerinin segmentini alıyor
    differs = known & (raw_segment != listings["segment"])
    assert differs[g].all() and g.sum() > 0.5 * differs.sum()            # ayrılanların yarıdan fazlası G
    rest = differs & ~g
    raw_rest, derived_rest = raw_segment[rest], listings.loc[rest, "segment"]
    lower = {segment: ORDER[ORDER.index(segment) - 1] for segment in ORDER[1:]}
    assert set(raw_rest) <= {"E", "F"}
    assert ((derived_rest == raw_rest.map(lower)) | (derived_rest == SPORT)).all()   # bir alt segment ya da spor
    assert differs.sum() < 0.05 * known.sum()                             # ilanların küçük bir kısmı


@pytest.mark.data
def test_series_and_segment_prices(run):
    cells = run["listings"].groupby(["series", "segment"])["price"].agg(["median", "size"])   # 2.3
    per_series = cells.reset_index().groupby("series")["segment"].nunique()
    assert set(per_series.index[per_series > 1]) == PERFORMANCE and (per_series == 1).mean() > 0.8
    for segment, (series, _) in cells["median"].groupby(level="segment").idxmax().items():
        assert (series in PERFORMANCE) == (segment != ORDER[0]), segment    # B dışında en pahalı hücre bir aile
    by_segment = cells["median"].groupby(level="segment")
    ratio = by_segment.max() / by_segment.min()
    assert (ratio[by_segment.size() > 1] > 1.5).all()                     # segment içinde belirgin fark
    assert any(series in PERFORMANCE for series, _ in cells.index[cells["size"] == 1])
    top_sizes = cells.loc[list(cells["median"].groupby(level="segment").idxmax()), "size"]
    assert 0 < (top_sizes == 1).sum() < len(top_sizes)                    # en pahalı hücrelerin bir kısmı tek ilan


@pytest.mark.data
def test_price_is_right_skewed_and_log_price_near_symmetric(run):
    listings = run["listings"]                                            # 3
    price = listings["price"]
    q = price.quantile([0.1, 0.5, 0.9])
    assert stats.skew(price) > 1 and price.mean() > price.median()
    assert q[0.9] - q[0.5] > 2 * (q[0.5] - q[0.1])                       # pahalı uç uzun bir kuyruk
    config = json.loads(data.COLLECTION_CONFIG.read_text(encoding="utf-8"))
    cap = max(config["brands"].get(brand, config["brands"]["DEFAULT"])["max"] for brand in listings["brand"].unique())
    edges = np.arange(0, price.max() + BIN, BIN)
    assert edges[-1] == cap and price.max() <= cap                       # son kova toplama tavanında bitiyor
    log_price = np.log1p(price)
    assert abs(stats.skew(log_price)) < min(0.5, 0.25 * stats.skew(price))
    lq, median = log_price.quantile([0.1, 0.5, 0.9]), np.log1p(price.median())
    assert (lq[0.9] - lq[0.5]) / (lq[0.5] - lq[0.1]) < 1.5                # medyanın iki yanı yakın
    assert 0.8 < (median - log_price.min()) / (log_price.max() - median) < 1.25


@pytest.mark.data
def test_raw_market_tables(run):
    listings = run["listings"]
    price = listings["price"]
    by_segment = listings.groupby("segment")["price"].agg(median="median", n="size").sort_values("median")   # 4.1
    assert list(by_segment.index) == ORDER[:-1] + [SPORT] + ORDER[-1:]  # B en ucuz, F en pahalı, S F'nin altında
    by_body = listings.groupby("kb_body_type")["price"].agg(median="median", n="size")
    by_body = by_body[by_body["n"] >= MIN_BODY_N].sort_values("median")
    shown = by_body.drop("missing")
    assert shown["median"].idxmin() == "Hatchback/3" and shown["median"].idxmax() == "Coupe"
    missing = listings["kb_body_type"] == "missing"
    assert by_body.at["missing", "median"] > 1.3 * price.median()         # medyanı yüksek
    assert listings.loc[missing, "model"].nunique() >= 10 and listings.loc[missing, "segment"].nunique() >= 3
    bodies_per_model = listings[~missing].groupby("model")["kb_body_type"].nunique()
    assert (bodies_per_model > 1).mean() > 0.1                           # aynı ad farklı kasa tiplerinde
    by_age = listings[listings["vehicle_age"] <= MAX_AGE].groupby("vehicle_age")["price"].agg(   # 4.2
        median="median", n="size", mean="mean")
    by_age = by_age[by_age["n"] >= MIN_AGE_N]
    below_limit = listings[listings["gb_mileage"] < KM_LIMIT]
    by_km = below_limit.groupby(below_limit["gb_mileage"] // KM_BIN * KM_BIN)["price"].agg(
        median="median", n="size", mean="mean")
    for table in [by_age, by_km]:
        assert stats.spearmanr(table.index, table["median"])[0] < -0.95   # düzenli düşüyor
        assert (table["median"].pct_change().dropna() < 0.02).all()       # kayda değer bir yükselme yok
        assert (table["mean"] > table["median"]).mean() > 0.75            # ortalama çoğu noktada üstte
    bmw, audi = (listings.loc[listings["brand"] == brand, "price"] for brand in ["bmw", "audi"])   # 4.3
    assert 1 < bmw.median() / audi.median() < 1.15                        # biraz yüksek
    assert abs(market.cliffs_delta(bmw, audi)) < 0.15                     # dağılımlar neredeyse iç içe


@pytest.mark.data
def test_no_natural_clusters(run):
    listings = run["listings"]                                            # 4.4
    numeric = listings[data.NUM].fillna(listings[data.NUM].median())
    scaled = StandardScaler().fit_transform(numeric)
    silhouette = pd.Series({k: silhouette_score(scaled, KMeans(k, random_state=SEED, n_init=10).fit(scaled).labels_)
                            for k in K_RANGE})
    assert silhouette.max() < 0.3 and silhouette.max() - silhouette.min() < 0.1


@pytest.mark.data
def test_what_explains_log_price(ladder):
    table = ladder["table"]                                               # 5.3
    oof = table["r2_out_of_fold"]
    assert oof["identity_segment"] < 0.5                                  # kaba kimlik küçük bir kısım
    assert oof["condition"] > oof["identity_segment"] + 0.2 and oof["identity_model"] > oof["condition"] + 0.05
    assert oof["condition_engine"] > oof["identity_segment"] + 0.3
    assert oof.idxmax() == "model_control" and table["r2_in_sample"].idxmax() == "model_control"
    condition_only = oof["model_control"] - oof["identity_model"]
    identity_only = oof["model_control"] - oof["condition"]
    shared = oof["model_control"] - condition_only - identity_only
    assert shared > max(condition_only, identity_only) and shared > 0.5 * oof["model_control"]
    assert oof["model_control"] > 0.9                                     # Özet: birlikte büyük kısmı
    gap = (table["r2_in_sample"] - oof).sort_values(ascending=False)
    assert gap.index[0] == "identity_model" and gap.iloc[0] > 3 * gap.iloc[1]


@pytest.mark.data
def test_absorbed_model_equals_the_dummies(fitted, ladder):
    fits, r2, in_sample = fitted["fits"], fitted["r2"], ladder["table"]["r2_in_sample"]   # 5.4: yöntem cümleleri
    assert np.allclose(ladder["dummy_coef"], fits["model_control"].params[TERM_NAMES], rtol=0, atol=1e-8)
    assert r2["model_control"] == pytest.approx(in_sample["model_control"], rel=0, abs=1e-9)
    assert r2["segment_control"] == pytest.approx(in_sample["segment_control"], rel=0, abs=1e-9)
    assert r2["no_identity"] == pytest.approx(in_sample["condition_engine"], rel=0, abs=1e-9)
    link = identity_link(fitted)                                          # dışarıda bırakılan değişken formülü
    assert np.allclose(link["coef"], link["column_gap"], rtol=0, atol=1e-10)


@pytest.mark.data
def test_effects_with_identity_held_fixed(fitted):
    coefs = fitted["coefs"]                                               # 5.4
    for name, table in coefs.items():
        for term in SIGNED_TERMS:
            assert table.at[term, "pct_hi"] < 0, (name, term)             # eksi yönde
            assert table.at[term, "pct_hi"] - table.at[term, "pct_lo"] < 0.5 * abs(table.at[term, "pct"])  # dar
    link = identity_link(fitted)
    moved = list(link.index[~link["contains_zero"]])
    assert 3 <= len(moved) <= 8 and {"age", "km100k", "painted", "changed", "hp100"} <= set(moved)
    t = (link["coef"] / link["se"]).abs().sort_values(ascending=False)
    assert set(t.index[:2]) == {"km100k", "hp100"}
    change = (coefs["no_identity"]["pct"] - coefs["model_control"]["pct"]).abs()
    assert set(change[moved].sort_values(ascending=False).index[:2]) == {"km100k", "hp100"}
    assert "litre" not in moved and change["litre"] > 0               # +1 litre kayıyor, fark hatanın içinde
    assert coefs["no_identity"].at["km100k", "pct"] > coefs["model_control"].at["km100k", "pct"] + 2   # km zayıf
    assert link.at["km100k", "ci_lo"] > 0                                 # kimlik bileşeniyle ilişkisi artıda
    no_identity, segment = coefs["no_identity"].at["hp100", "coef"], coefs["segment_control"].at["hp100", "coef"]
    assert (no_identity - segment) / no_identity > 0.5                    # yarıdan fazlası segment kontrolünde gidiyor
    assert coefs["no_identity"].at["hp100", "pct"] > 2 * coefs["model_control"].at["hp100", "pct"]
    assert change[["age", "painted", "changed"]].max() < 0.5 * change[["km100k", "hp100"]].min()   # farkı küçük
    width = {name: coefs[name]["ci_hi"] - coefs[name]["ci_lo"] for name in ["segment_control", "model_control"]}
    assert width["model_control"]["hp100"] > 1.5 * width["segment_control"]["hp100"]
    assert 0.85 < width["model_control"]["litre"] / width["segment_control"]["litre"] < 1.15   # litre: aynı
    for table in coefs.values():                                          # +1 litre üç sütunda da geniş
        assert table.at["litre", "pct_hi"] - table.at["litre", "pct_lo"] > table.at["litre", "pct"]


@pytest.mark.data
def test_column_differences(fitted):
    reg_table, fits, coefs = fitted["reg_table"], fitted["fits"], fitted["coefs"]   # 5.5
    _, bp_p = het_breuschpagan(fits["segment_control"].resid, fits["segment_control"].model.exog)[:2]
    assert bp_p < 1e-10
    first = hedonic.difference_test(fits["no_identity"], fits["segment_control"], reg_table["model"], TERM_NAMES)
    second = hedonic.difference_test(fits["segment_control"], fits["model_control"], reg_table["model"], TERM_NAMES)
    assert set(first.index[first["significant"]]) == {"km100k", "heavy_damage", "painted", "changed", "hp100"}
    assert set(first["diff"].abs().sort_values(ascending=False).index[:2]) == {"km100k", "hp100"}
    moved = list(second.index[second["significant"]])
    assert set(moved) == {"age", "age:km100k", "heavy_damage", "painted"}
    segment, model = coefs["segment_control"].loc[moved], coefs["model_control"].loc[moved]
    assert ((segment["pct"] - model["pct"]).abs() < 1.5).all()           # etki tablosunda küçük
    assert (np.sign(segment["coef"]) == np.sign(model["coef"])).all()   # yönleri değişmiyor
    for name in ["segment_control", "model_control"]:
        formula, absorb = COLUMNS[name]
        by_series, _ = hedonic.fit_clustered(reg_table, formula, cluster="series", absorb=absorb, tracked=TERM_NAMES)
        zero = {cluster: set(table.index[table["contains_zero"]]) for cluster, table in
                [("model", coefs[name]), ("series", hedonic.coefficient_table(by_series, TERM_NAMES))]}
        assert zero["model"] < zero["series"], name                       # seriye göre kümede artıyor


@pytest.mark.data
def test_centring_removes_the_age_mileage_link(fitted):
    reg_table = fitted["reg_table"]                                       # 5.6
    rhs = f"{TERMS} + {CONTROLS}"
    uncentred = reg_table.assign(age=reg_table["vehicle_age"], km100k=reg_table["gb_mileage"] / 1e5)
    designs = {"centred": patsy.dmatrix(rhs, reg_table, return_type="dataframe"),
               "uncentred": patsy.dmatrix(rhs, uncentred, return_type="dataframe")}
    vif = pd.DataFrame({name: [variance_inflation_factor(x.to_numpy(), x.columns.get_loc(term))
                               for term in TERM_NAMES] for name, x in designs.items()}, index=TERM_NAMES)
    assert (vif["centred"] < 10).all()
    assert (vif.loc[AGE_KM_TERMS, "uncentred"] > 20).all()
    assert (vif.loc[AGE_KM_TERMS, "centred"] < 0.25 * vif.loc[AGE_KM_TERMS, "uncentred"]).all()
    assert np.allclose(vif.loc[ENGINE_TERMS, "centred"], vif.loc[ENGINE_TERMS, "uncentred"], rtol=1e-6)
    y = reg_table["log_price"].to_numpy()
    fitted_values = [x.to_numpy() @ np.linalg.lstsq(x.to_numpy(), y, rcond=None)[0] for x in designs.values()]
    assert np.allclose(*fitted_values, rtol=0, atol=1e-8)                 # tahminler (ve R²) değişmiyor


@pytest.mark.data
def test_age_steps(fitted):
    reg_table = fitted["reg_table"]                                       # 5.7
    steps_table = reg_table.assign(age_years=reg_table["vehicle_age"], km_raw=reg_table["gb_mileage"] / 1e5)
    fit_steps, _ = hedonic.fit_clustered(steps_table, STEP_FORMULA, cluster="model", absorb="model",
                                         tracked=[f"C(age_years)[T.{age}]" for step in AGE_STEPS for age in step])
    names = list(fit_steps.params.index)

    def step_weights(start, end):
        weights = np.zeros(len(names))
        weights[names.index(f"C(age_years)[T.{end}]")] = 1 / (end - start)
        weights[names.index(f"C(age_years)[T.{start}]")] = -1 / (end - start)
        return weights

    steps = []
    for start, end in AGE_STEPS:
        test = fit_steps.t_test(step_weights(start, end))
        low, high = test.conf_int(hedonic.ALPHA)[0]
        steps.append({"pct": hedonic.pct_effect(test.effect[0]), "pct_lo": hedonic.pct_effect(low),
                      "pct_hi": hedonic.pct_effect(high)})
    steps = pd.DataFrame(steps)
    assert (steps["pct_hi"] < 0).all()                                    # her basamak bir düşüş
    steepest, slowest = steps["pct"].idxmin(), steps["pct"].idxmax()
    assert 0 < steepest < len(AGE_STEPS) - 1 and slowest == len(AGE_STEPS) - 1   # ortada en dik, yaşlıda en yavaş
    contrast = fit_steps.t_test(step_weights(*AGE_STEPS[steepest]) - step_weights(*AGE_STEPS[slowest]))
    assert float(contrast.pvalue) < hedonic.ALPHA                         # hız gerçekten yaşa göre değişiyor
    age_row = fitted["coefs"]["model_control"].loc["age"]
    outside = ~steps["pct"].between(age_row["pct_lo"], age_row["pct_hi"])
    assert 0 < outside.sum() < len(steps)                                 # bir kısmı tek sayının aralığı dışında


@pytest.mark.data
def test_painted_and_changed_part_counts(fitted):
    by_count = count_effects(fitted["reg_table"], fitted["coefs"]["model_control"])   # 5.8
    painted, changed = by_count["painted"], by_count["changed"]
    assert painted.at[1, "pct_hi"] < painted.at[1, "linear"]             # tek boyalı parça doğrusaldan fazla
    assert painted.at[COUNT_TOP, "pct_lo"] > painted.at[COUNT_TOP, "first_repeated"]   # 5+ tekrardan az
    first = -painted.at[1, "coef"]
    later = -painted["coef"].diff().loc[2:COUNT_TOP - 1]                 # 2., 3. ve 4. parçanın her biri
    per_later_part = (painted.at[1, "coef"] - painted.at[COUNT_TOP, "coef"]) / (COUNT_TOP - 1)
    assert (later < first).all() and per_later_part < 0.75 * first      # sonrakiler ortalamada daha az
    inside = changed["linear"].between(changed["pct_lo"], changed["pct_hi"])
    assert inside.loc[2:].all()                                           # değişen parça doğrusala yakın
    assert changed.at[1, "pct_hi"] < changed.at[1, "linear"]             # yalnız ilki daha fazla düşürüyor


@pytest.mark.data
def test_engine_within_car_model(run, fitted):
    listings, reg_table, coefs = run["listings"], fitted["reg_table"], fitted["coefs"]   # 5.9
    hp = reg_table["power_hp_val"]
    hp_by_model = hp.groupby(reg_table["model"])
    assert 0.38 < (hp_by_model.nunique() > 1).mean() < 0.6               # yarısına yakınında değişiyor
    assert (hp - hp_by_model.transform("mean")).std() < 0.3 * hp.std()   # genel yayılımın küçük bir kesri
    model_control = coefs["model_control"].loc[ENGINE_TERMS]
    assert (model_control["pct_hi"] - model_control["pct_lo"] > model_control["pct"].abs()).all()   # aralıklar geniş
    by_ratio = {}
    for ratio in [1.25, spec_rule.RATIO, 2.0]:
        flagged, _ = spec_rule.spec_outliers(listings, ratio=ratio)
        kept = reg_table[~flagged.loc[reg_table.index]]
        fit, _ = hedonic.fit_clustered(kept, COLUMNS["model_control"][0], cluster="model", absorb="model",
                                       tracked=TERM_NAMES)
        by_ratio[ratio] = {"n": len(reg_table) - len(kept),
                           **hedonic.coefficient_table(fit, ["hp100"]).loc["hp100", ["pct", "pct_lo", "pct_hi"]]}
    by_ratio = pd.DataFrame(by_ratio).T
    rule = by_ratio.loc[spec_rule.RATIO]
    assert rule["n"] < 0.001 * len(reg_table)                             # az sayıda ilan
    shift = by_ratio["pct"] - coefs["model_control"].at["hp100", "pct"]
    assert shift[spec_rule.RATIO] > 4 and rule["pct_hi"] - rule["pct_lo"] > rule["pct"]   # belirgin kayma, geniş
    assert by_ratio["n"].is_monotonic_decreasing and by_ratio["n"].iloc[0] > 10 * by_ratio["n"].iloc[-1]
    assert (shift > 4).all() and by_ratio["pct"].max() - by_ratio["pct"].min() < 0.3 * shift.min()   # aynı yer
    assert by_ratio["n"].iloc[-1] < 20 and shift.iloc[-1] > 0.75 * shift[spec_rule.RATIO]   # birkaç uç ilan
    assert reg_table["power_hp_val"].corr(reg_table["engine_cc_val"]) > 0.6   # güçlü biçimde bağlı


@pytest.mark.data
def test_unspecified_heavy_damage_is_close_to_none(run, fitted):
    reg_table, coefs = fitted["reg_table"], fitted["coefs"]              # 5.10
    record = run["rows_raw"].loc[reg_table.index, "is_heavy_damaged"].astype("boolean")
    damage_table = reg_table.assign(damage_record=np.select(
        [record.isna().to_numpy(), record.fillna(False).to_numpy(dtype=bool)], ["unspecified", "yes"], default="no"))
    effects = {}
    for name, (formula, absorb) in COLUMNS.items():
        fit, _ = hedonic.fit_clustered(damage_table, formula.replace("heavy_damage", DAMAGE_TERM), cluster="model",
                                       absorb=absorb, tracked=[DAMAGE_YES, DAMAGE_UNSPECIFIED])
        effects[name] = pd.concat([coefs[name].loc[["heavy_damage"]],
                                   hedonic.coefficient_table(fit, [DAMAGE_YES, DAMAGE_UNSPECIFIED])])
    for name in ["segment_control", "model_control"]:
        table = effects[name]
        assert abs(table.at[DAMAGE_UNSPECIFIED, "pct"]) < 0.15 * abs(table.at[DAMAGE_YES, "pct"])   # çok küçük
    for name, table in effects.items():
        old, new = table.loc["heavy_damage"], table.loc[DAMAGE_YES]
        assert old["pct_lo"] < new["pct_hi"] and new["pct_lo"] < old["pct_hi"], name   # aralıklar örtüşüyor
        assert abs(old["pct"] - new["pct"]) < 2.5, name                   # iki kodlamada yakın
    unspecified = {name: table.loc[DAMAGE_UNSPECIFIED] for name, table in effects.items()}
    assert unspecified["no_identity"]["pct_lo"] > 0 and unspecified["no_identity"]["pct"] < 5   # biraz pahalı
    for name in ["segment_control", "model_control"]:
        assert abs(unspecified[name]["pct"]) < abs(unspecified["no_identity"]["pct"])   # kimlik girince küçülüyor
