"""
test_real_data_price_model.py
3. defterin metnindeki nitel cümleler, gerçek veride (data işareti). Hesaplar defterdeki hücrelerle aynı; ağır adımlar
defterle aynı çağrılarla önbellekten okunur, kayıt yoksa koşar (dakikalar). Defterin başlık sayıları (tests/baselines/)
tek tek sayıları korur; bu testler tabloların okunuşunu korur: sıra, yön, "çok gerisinde / pratikte eşit".
  - 1.1-1.3: dokuz kategorik, on dört sayısal kolon, araç modeli için 150, seri için 20 SVD kolonu; erken durdurma
    ağaç sınırından önce duruyor.
  - 1.4: MedAE MAE'den belirgin küçük, RMSE MAE'den de büyük; MAPE tek haneli; R² neredeyse bir; erken durdurma
    katlar arasında farklı turlarda duruyor.
  - 2.1-2.2: iki taban tahmin modelinin çok gerisinde; araç modeli + yıl medyanı seri + yıl medyanından biraz iyi;
    ilanların çok büyük kısmı kendi hücresinden; merdiven her indiğinde hata belirgin büyüyor, en alt basamakta R² eksi;
    emsal yoksa taban çöküyor (Özet).
  - 2.3-2.4: ilanların çoğu emsalli, emsalsiz ve ince hücredekiler küçük pay; taban kendi hücresini bulduğu ilanlarda
    da belirgin geride, fark alt basamaklardan gelmiyor.
  - 2.5: aynı matrislerdeki CatBoost pratikte eşit, fark ölçüden ölçüye yön değiştiriyor, R² dört haneye kadar aynı;
    kendi metin işleyişli CatBoost ikisinin de biraz gerisinde.
  - 3: üçüncü kol temel koşumun kaydı; yalnız markayla hata belirgin büyüyor; marka eklemek yuvarlanmış ölçülerde yalnız
    MAE'nin son hanesini oynatıyor, erken durdurma aynı turlarda; her seri tek markaya ait.
  - 4: km ve yaş en çok taşıyor, sonra hasar grubu ve araç modelinin adı; hasar grubu tek tek toplamından fazla,
    en çok ağır hasar; araç modeli adı belirgin, seri adı az, ikisi birlikte toplamdan büyük; motor grubu RMSE'yi çok az
    büyütüp MAPE'yi düşürüyor; güç çıkınca iki ölçü küçülüyor.
  - 5: son tahmin modeli katların ağaç sayılarının medyanıyla, bir katın matrisiyle aynı kolonlarla.
"""
import numpy as np
import pandas as pd
import pytest

from lib import cache, data, folds, model

MIN_COMPS = 5
LIRA = ["mae", "medae", "rmse"]
ERRORS = LIRA + ["mape"]                                         # büyüdükçe kötü; R² ayrı
KINDS = ["categorical", "numeric", "model", "series"]
ARMS = {"brand_only": ["model", "series", "segment"], "series_model": ["brand"], "brand_series_model": []}
GROUPS = {"engine": ["power_hp_val", "engine_cc_val"],
          "damage": ["roof_state", "hood_state", "trunk_state", "door_changed", "door_painted", "door_local",
                     "fender_changed", "fender_painted", "fender_local", "bumper_changed", "bumper_painted",
                     "bumper_local", "is_heavy_damaged"],
          "model_series": ["model", "series"]}


def build_run():
    """Defterin ilanları, katları, 1.2'nin matrisi ve temel koşumu (Kurulum, 1.1-1.4)."""
    listings = data.add_features(data.load_rows())
    table = listings[data.FEATURES + ["price"]]
    price = table["price"].to_numpy(dtype=float)
    cv = folds.make_folds(len(table))
    X_train, _, categorical = model.fold_matrices(table, *cv[0])
    base = cache.load_or_run(model.oof_lightgbm, table, cv)
    base_price = np.expm1(base["pred_log"])
    return {"listings": listings, "table": table, "price": price, "cv": cv, "X_train": X_train,
            "categorical": categorical, "base": base, "base_price": base_price,
            "base_metrics": model.price_metrics(price, base_price)}


def build_lofo(run):
    """4.1'in çıkarmaları ve tablosu: her çıkarmada RMSE ve MAPE farkı, büyükten küçüğe RMSE farkına göre."""
    removals = {column: [column] for column in data.NUM}
    for members in GROUPS.values():
        removals.update({column: [column] for column in members if column not in removals})
    removals.update(GROUPS)
    rows = {}
    for name, drop in removals.items():
        lofo_run = cache.load_or_run(model.oof_lightgbm, run["table"], run["cv"], drop=drop)
        removed = model.price_metrics(run["price"], np.expm1(lofo_run["pred_log"]))
        rows[name] = {"d_rmse": removed["rmse"] - run["base_metrics"]["rmse"],
                      "d_mape": removed["mape"] - run["base_metrics"]["mape"]}
    return pd.DataFrame(rows).T.sort_values("d_rmse", ascending=False)


@pytest.fixture(scope="module")
def run():
    return build_run()


@pytest.fixture(scope="module")
def lofo(run):
    return build_lofo(run)


def metric_table(price, predictions):
    """Defterin metric_table'ı: her tahmin için beş hata ölçüsü, gösterildiği gibi yuvarlanmış."""
    table = pd.DataFrame({name: model.price_metrics(price, pred) for name, pred in predictions.items()}).T
    rounded = table.round({"mae": 0, "medae": 0, "rmse": 0, "mape": 2, "r2": 4})
    return rounded.astype({"mae": int, "medae": int, "rmse": int})


def column_kinds(columns, categorical):
    """Defterin column_kinds'ı: tür başına matris kolonu sayısı (1.2 ve 5)."""
    kinds = ["categorical" if c in categorical else c.split("_")[0] if c.startswith(("model_", "series_"))
             else "numeric" for c in columns]
    return pd.Series(kinds).value_counts().reindex(KINDS)


@pytest.mark.data
def test_matrix_and_base_run(run):
    kinds = column_kinds(run["X_train"].columns, run["categorical"])                       # 1.1-1.2
    assert kinds.tolist() == [9, 14, model.TEXT_SVD["model"], model.TEXT_SVD["series"]]
    assert len(data.CAT) == 9 and len(data.NUM) == 14 and data.TEXT == ["model", "series"]
    trees, metrics = run["base"]["trees"], run["base_metrics"]
    assert max(trees) < model.LGB_PARAMS["n_estimators"]                                  # 1.3: sınırdan önce durur
    assert metrics["medae"] < 0.8 * metrics["mae"] and metrics["rmse"] > 1.4 * metrics["mae"]   # 1.4
    assert metrics["mape"] < 10 and metrics["r2"] > 0.95                                  # tek haneli; neredeyse tamamı
    assert max(trees) - min(trees) >= 20                                                  # farklı turlarda duruyor


@pytest.mark.data
def test_median_baselines_are_far_behind(run):
    listings, price, cv = run["listings"], run["price"], run["cv"]
    series_pred, _ = model.median_baseline(listings["series"], listings["gb_year"], price, cv)
    dealer_pred, dealer_rung = model.median_baseline(listings["model"], listings["gb_year"], price, cv)
    metrics = {name: model.price_metrics(price, pred) for name, pred in
               {"series_year": series_pred, "model_year": dealer_pred, "lightgbm": run["base_price"]}.items()}
    for name in ["series_year", "model_year"]:                                            # 2.1: çok gerisinde
        assert all(metrics[name][m] > 1.5 * metrics["lightgbm"][m] for m in ERRORS), name
    assert all(metrics["model_year"][m] < metrics["series_year"][m] for m in ERRORS)      # biraz iyi
    assert metrics["model_year"]["r2"] > metrics["series_year"]["r2"]
    gap_between = metrics["series_year"]["mape"] - metrics["model_year"]["mape"]
    assert gap_between < 0.2 * (metrics["model_year"]["mape"] - metrics["lightgbm"]["mape"])
    rungs = pd.DataFrame({rung: {"share": 100 * (dealer_rung == rung).mean(),
                                 **model.price_metrics(price[dealer_rung == rung], dealer_pred[dealer_rung == rung])}
                          for rung in ["key_year", "key", "overall"]}).T                  # 2.2
    assert rungs.at["key_year", "share"] > 90                                             # çoğu kendi hücresinden
    for measure in ["mae", "mape"]:                                                       # her inişte büyüyor
        assert (rungs[measure].iloc[1:].to_numpy() > 1.5 * rungs[measure].iloc[:-1].to_numpy()).all(), measure
    assert rungs.at["overall", "r2"] < 0
    cell_size = listings.groupby(["model", "gb_year"])["price"].transform("size")        # 2.3
    singleton = (cell_size == 1).to_numpy()
    no_comparable = model.price_metrics(price[singleton], dealer_pred[singleton])         # Özet: emsal yoksa çöküyor
    assert no_comparable["mape"] > 2.5 * rungs.at["key_year", "mape"] and no_comparable["r2"] < 0.6
    assert 100 * (cell_size >= MIN_COMPS).mean() > 85 and 100 * singleton.mean() < 5
    assert 100 * (cell_size < MIN_COMPS).mean() < 15                                      # emsalsiz ve ince: küçük pay
    own_cell = dealer_rung == "key_year"                                                  # 2.4
    gap = {name: np.abs(price - dealer_pred)[mask].mean() - np.abs(price - run["base_price"])[mask].mean()
           for name, mask in {"all": np.ones(len(price), dtype=bool), "own_cell": own_cell}.items()}
    improvement = 100 * gap["own_cell"] / np.abs(price - dealer_pred)[own_cell].mean()
    improvement_all = 100 * gap["all"] / np.abs(price - dealer_pred).mean()
    assert improvement > 30 and improvement > 0.9 * improvement_all                       # alt basamaklardan gelmiyor


@pytest.mark.data
def test_catboost_side_by_side(run):
    price = run["price"]                                                                  # 2.5
    cb_svd = cache.load_or_run(model.oof_catboost, run["table"], run["cv"])
    cb_native = cache.load_or_run(model.oof_catboost_native, run["table"], run["cv"])
    lgb, cb = run["base_metrics"], model.price_metrics(price, np.expm1(cb_svd))
    native = model.price_metrics(price, np.expm1(cb_native))
    gaps = pd.Series({name: cb[name] - lgb[name] for name in ERRORS})
    assert (gaps.abs() / pd.Series(lgb)[ERRORS]).max() < 0.015                            # pratikte eşit
    assert (gaps > 0).any() and (gaps < 0).any()                                          # ölçüden ölçüye yön değişiyor
    assert round(cb["r2"], 4) == round(lgb["r2"], 4)
    for name in ERRORS:                                                                   # ikisinin biraz gerisinde
        assert max(lgb[name], cb[name]) < native[name] < 1.05 * min(lgb[name], cb[name]), name
    assert native["r2"] < min(lgb["r2"], cb["r2"])


@pytest.mark.data
def test_brand_adds_nothing(run):
    price, base = run["price"], run["base"]                                               # 3
    arms = {name: cache.load_or_run(model.oof_lightgbm, run["table"], run["cv"], drop=drop)
            for name, drop in ARMS.items()}
    assert np.array_equal(arms["brand_series_model"]["pred_log"], base["pred_log"])      # aynı kayıt
    metrics = {name: model.price_metrics(price, np.expm1(arm["pred_log"])) for name, arm in arms.items()}
    assert all(metrics["brand_only"][m] > 1.2 * run["base_metrics"][m] for m in ["mae", "rmse", "mape"])
    shown = metric_table(price, {name: np.expm1(arm["pred_log"]) for name, arm in arms.items()})
    same = ["medae", "rmse", "mape", "r2"]
    assert (shown.loc["series_model", same] == shown.loc["brand_series_model", same]).all()
    assert 0 < abs(shown.at["series_model", "mae"] - shown.at["brand_series_model", "mae"]) < 10   # MAE'nin son hanesi
    assert arms["series_model"]["trees"] == arms["brand_series_model"]["trees"]           # aynı turlarda
    assert run["listings"].groupby("series")["brand"].nunique().max() == 1                # her seri tek markaya ait


@pytest.mark.data
def test_lofo_reading(run, lofo):
    for measure in ["d_rmse", "d_mape"]:                                                  # 4: iki ölçüde de
        order = list(lofo[measure].sort_values(ascending=False).index)
        assert order[:3] == ["gb_mileage", "vehicle_age", "damage"], measure
        assert set(order[3:5]) == {"model_series", "model"}, measure                      # sonra araç modelinin adı
        singles = lofo.loc[GROUPS["damage"], measure]
        assert lofo.at["damage", measure] > 1.3 * singles.sum()                           # tek tek toplamından fazla
        assert singles.idxmax() == "is_heavy_damaged"
        assert lofo.at["model", measure] > 4 * lofo.at["series", measure] > 0             # ad belirgin, seri az
        assert lofo.at["model_series", measure] > lofo.at["model", measure] + lofo.at["series", measure]
        assert lofo.at["power_hp_val", measure] < 0                                       # güç çıkınca küçülüyor
    assert 0 < lofo.at["engine", "d_rmse"] < 0.01 * run["base_metrics"]["rmse"]           # motor: RMSE çok az büyüyor
    assert lofo.at["engine", "d_mape"] < 0                                                # MAPE biraz düşüyor


@pytest.mark.data
def test_final_model(run):
    final_trees = int(np.median(run["base"]["trees"]))                                    # 5
    final = cache.load_or_run(model.fit_final, run["table"], final_trees)
    assert final.booster_.num_trees() == final_trees == sorted(run["base"]["trees"])[2]   # ortadaki ağaç sayısı
    assert list(final.feature_name_) == list(run["X_train"].columns)                      # bir katın kolonları
    assert column_kinds(final.feature_name_, run["categorical"]).tolist() == column_kinds(
        run["X_train"].columns, run["categorical"]).tolist()
