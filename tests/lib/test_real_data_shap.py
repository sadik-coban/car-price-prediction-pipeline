"""
test_real_data_shap.py
5. defterin metnindeki cümleler, gerçek veride (data işareti). Ağır adımlar defterle aynı çağrılarla önbellekten okunur;
kayıt yoksa koşar (birkaç dakika).
  - Terimler ve 1.2: yeniden kurulan kat modelleri temel koşumun kat dışı tahminlerini bit bit veriyor; taban + katkılar
    tahmini veriyor; son LightGBM'in taban değeri eğitim ilanlarındaki log tahminlerinin ortalaması.
  - 2: örnek ilanın yaşı en büyük dokuz kalemin arasında değil; ₺ hatası ilanların ortasına yakın.
  - 4.1-4.3: yaş ve km arttıkça katkı azalıyor, güç arttıkça artıyor; gücün bant medyanları her bantta büyüyor; km
    adımlarında ortadaki en büyük, sonuncusu en küçük; yaşın ortalama |katkısı| V biçiminde; tek bölmeyi yaş veriyor ve
    genç tarafta yaşın ortalama |katkısı| büyük.
  - 4.4 ve 5.4: aynı km bandında km'nin katkısı LightGBM'de genç araçta daha eksi, iki CatBoost'ta yaşlı araçta;
    yaş + km toplamının ilan başına korelasyonu ayrı ayrı katkılarınkinden yüksek.
  - 5.2: LightGBM'de ve aynı matrisli CatBoost'ta tavan, kaput, bagaj, vites ve kasa tipi kalemleri kendi kolonlarını
    izliyor; kendi metin işleyişli CatBoost'ta dokuz kategorik kalemin hiçbiri izlemiyor ve "seri adı" kalemini en
    çok kaput durumu açıklıyor.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

from lib import cache, data, errors, folds, model, shap_summary, shap_tools

KM_WINDOWS = [(0, 50_000), (100_000, 150_000), (200_000, 250_000), (350_000, np.inf)]
HP_BANDS = [(0, 150), (150, 200), (200, 250), (250, np.inf)]
AGE_BANDS = [(0, 5), (5, 9), (9, 13), (13, 17), (17, 100)]


@pytest.fixture(scope="module")
def run():
    """Defterin ilanları, kat dışı tahminleri ve SHAP kayıtları (önbellekten)."""
    listings = data.add_features(data.load_rows())
    table = listings[data.FEATURES + ["price"]]
    cv = folds.make_folds(len(table))
    oof = model.base_oof(listings)
    explained = cache.load_or_run(shap_tools.oof_shap, table, cv, oof["pred_log"].to_numpy())
    trees = int(np.median(cache.load_or_run(model.oof_lightgbm, table, cv)["trees"]))
    variants = {"lightgbm": cache.load_or_run(shap_tools.final_lightgbm_shap, table, trees),
                "catboost": cache.load_or_run(shap_tools.final_catboost_shap, table),
                "catboost_native": cache.load_or_run(shap_tools.final_catboost_native_shap, table)}
    return {"listings": listings, "oof": oof, "explained": explained, "variants": variants}


def km_band_medians(listings, km_values):
    """150-250 bin km bandında km'nin katkısının medyanı: (10 yaş altı, 10 yaş ve üstü)."""
    km, age = listings["gb_mileage"].to_numpy(dtype=float), listings["vehicle_age"].to_numpy(dtype=float)
    band = (km >= 150_000) & (km < 250_000)
    km_values = np.asarray(km_values, dtype=float)
    return np.median(km_values[band & (age < 10)]), np.median(km_values[band & (age >= 10)])


@pytest.mark.data
def test_refit_is_the_base_run_and_adds_up(run):
    explained = run["explained"]
    assert np.array_equal(explained["pred_log"], run["oof"]["pred_log"].to_numpy())
    assert np.allclose(explained["values"].sum(axis=1) + explained["base"], explained["pred_log"], rtol=0, atol=1e-9)
    final = run["variants"]["lightgbm"]
    assert final["base"] == pytest.approx(final["pred_log"].mean(), rel=0, abs=1e-9)


@pytest.mark.data
def test_example_listing(run):
    listings, oof, values = run["listings"], run["oof"], run["explained"]["values"]
    price = listings["price"].to_numpy(dtype=float)
    chosen = shap_summary.median_listing(np.abs(errors.residual_pct(price, oof["pred_price"].to_numpy())))
    row = values.iloc[chosen].drop(["model", "series"])
    row["model_series"] = values.iloc[chosen][["model", "series"]].sum()
    assert "vehicle_age" not in row.abs().sort_values(ascending=False).index[:9]
    lira_gap = np.abs(price - oof["pred_price"].to_numpy())
    assert 40 < 100 * (lira_gap < lira_gap[chosen]).mean() < 60


@pytest.mark.data
def test_direction_and_shape(run):
    listings, values = run["listings"], run["explained"]["values"]
    for item, sign in [("vehicle_age", -1), ("gb_mileage", -1), ("power_hp_val", 1)]:
        x = listings[item].to_numpy(dtype=float)
        known = np.isfinite(x)
        assert sign * pd.Series(x[known]).corr(pd.Series(values[item].to_numpy()[known]), method="spearman") > 0.8
    power, power_s = listings["power_hp_val"].to_numpy(dtype=float), values["power_hp_val"].to_numpy()
    medians = [np.median(power_s[(power >= low) & (power < high)]) for low, high in HP_BANDS]
    assert np.all(np.diff(medians) > 0)
    _, steps = shap_summary.window_steps(listings["gb_mileage"], values["gb_mileage"], KM_WINDOWS)
    drops = steps["drop_per_100k"].to_numpy()
    assert drops.argmax() == 1 and drops.argmin() == len(drops) - 1
    age, age_s = listings["vehicle_age"].to_numpy(dtype=float), values["vehicle_age"].to_numpy()
    by_band = [np.abs(age_s[(age >= low) & (age < high)]).mean() for low, high in AGE_BANDS]
    assert np.argmin(by_band) == 2 and by_band[0] > by_band[1] > by_band[2] < by_band[3] < by_band[4]
    fine = shap_summary.group_sums(values, {**{c: [c] for c in data.CAT + data.NUM}, "model_series": data.TEXT})
    tree = DecisionTreeRegressor(max_leaf_nodes=2, random_state=42).fit(listings[data.NUM], fine)
    assert data.NUM[tree.tree_.feature[0]] == "vehicle_age"
    left = tree.apply(listings[data.NUM]) == tree.tree_.children_left[0]
    assert np.abs(age_s[left]).mean() > np.abs(age_s[~left]).mean()


@pytest.mark.data
def test_age_and_mileage_split_depends_on_the_model(run):
    listings, variants = run["listings"], run["variants"]
    young, old = km_band_medians(listings, run["explained"]["values"]["gb_mileage"])
    assert young < old                                                      # LightGBM: genç araçta daha eksi
    for name in ["catboost", "catboost_native"]:
        young, old = km_band_medians(listings, variants[name]["values"]["gb_mileage"])
        assert young > old                                                  # CatBoost: yaşlı araçta daha eksi
        base, other = variants["lightgbm"]["values"], variants[name]["values"]
        corr = {key: np.corrcoef(base[cols].sum(axis=1), other[cols].sum(axis=1))[0, 1]
                for key, cols in {"age": ["vehicle_age"], "km": ["gb_mileage"],
                                  "both": ["vehicle_age", "gb_mileage"]}.items()}
        assert corr["both"] > corr["age"] and corr["both"] > corr["km"]


@pytest.mark.data
def test_native_catboost_labels_do_not_follow_their_columns(run):
    listings, variants = run["listings"], run["variants"]
    for name in ["lightgbm", "catboost"]:
        for item in ["roof_state", "hood_state", "trunk_state", "kb_transmission", "kb_body_type"]:
            assert shap_summary.own_share(variants[name]["values"][item], listings[item]) > 0.5
    native = variants["catboost_native"]["values"]
    assert all(shap_summary.own_share(native[item], listings[item]) < 0.2 for item in data.CAT)
    series_by = {column: shap_summary.own_share(native["series"], listings[column]) for column in data.CAT + ["series"]}
    assert max(series_by, key=series_by.get) == "hood_state"
    assert all(shap_summary.own_share(native[item], listings[item]) > 0.8
               for item in ["vehicle_age", "gb_mileage", "power_hp_val"])
