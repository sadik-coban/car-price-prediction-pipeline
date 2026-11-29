"""
test_real_data_price_model.py
3. defterin metnindeki nitel cümleler, gerçek veride (data işareti). Hesaplar defterdeki hücrelerle aynı; ağır adımlar
defterle aynı çağrılarla önbellekten okunur, kayıt yoksa koşar (dakikalar). Defterin başlık sayıları (tests/baselines/)
tek tek sayıları korur; bu testler tabloların okunuşunu korur: sıra, yön, "çok gerisinde / pratikte eşit".
  - 1.1-1.3: dokuz kategorik, on dört sayısal kolon, araç modeli için 150, seri için 20 SVD kolonu; erken durdurma
    ağaç sınırından önce duruyor.
  - 1.4: MedAE MAE'den belirgin küçük, RMSE MAE'den de büyük; MAPE tek haneli; R² neredeyse bir; erken durdurma
    katlar arasında farklı turlarda duruyor.
  - 1.5: dört iç koşum ve medyanları; kata bakılmadan seçilen ağaç sayıları çoğu katta küçük ve iç koşumlar arasında
    geniş oynuyor; hata ölçüleri neredeyse aynı; MAE, RMSE ve MAPE'de temel koşum biraz daha iyi, RMSE ve MAPE'de
    aralık sıfırı dışlıyor; MAPE farkı son hane büyüklüğünde; MedAE ters yönde; ağaç sayısı onlarca oynasa da kat
    hatası değişmiyor; iyimserlik anlamlı ölçüde değil.
  - 2.1-2.2: iki taban tahmin modelinin çok gerisinde; araç modeli + yıl medyanı seri + yıl medyanından biraz iyi;
    ilanların çok büyük kısmı kendi hücresinden; merdiven her indiğinde hata belirgin büyüyor, en alt basamakta R² eksi;
    emsal yoksa taban çöküyor (Özet).
  - 2.3-2.4: ilanların çoğu emsalli, emsalsiz ve ince hücredekiler küçük pay; taban kendi hücresini bulduğu ilanlarda
    da belirgin geride, fark alt basamaklardan gelmiyor.
  - 2.5: aynı matrislerdeki CatBoost pratikte eşit, fark ölçüden ölçüye yön değiştiriyor, R² dört haneye kadar aynı;
    kendi metin işleyişli CatBoost ikisinin de biraz gerisinde.
  - 3: üçüncü kol temel koşumun kaydı; yalnız markayla hata belirgin büyüyor; marka eklemek yuvarlanmış ölçülerde yalnız
    MAE'nin son hanesini oynatıyor, erken durdurma aynı turlarda; her seri tek markaya ait.
  - 4.1: km ve yaş en çok taşıyor, sonra hasar grubu ve araç modelinin adı; hasar grubu tek tek toplamından fazla,
    en çok ağır hasar; araç modeli adı belirgin, seri adı az, ikisi birlikte toplamdan büyük; motor grubu RMSE'yi çok az
    büyütüp MAPE'yi düşürüyor; güç çıkınca iki ölçü küçülüyor; tablonun alt yarısı plasebolarla aynı büyüklükte.
  - 4.2: plasebolar iki ölçüde artıda, aralıklar MAPE'de dördünde de, RMSE'de bir kısmında sıfırın üstünde, bedel küçük;
    renk MAPE'yi beş katın beşinde düşürüyor, plasebosu ters yönde, RMSE'de değişiklik yok; satıcı tipi, takas ve
    garantide aralıklar sıfırı içeriyor; takasın MAPE farkı her katta artıda; dördü birlikte rengin hâline çok yakın.
  - 5: son tahmin modeli katların ağaç sayılarının medyanıyla, bir katın matrisiyle aynı kolonlarla.
"""
import numpy as np
import pandas as pd
import pytest

from lib import cache, data, early_stop, folds, model

SEED = 42
N_RESAMPLES = 2000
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
ADDED = ["kb_color", "kb_seller_type", "kb_trade_available", "gb_warranty_status"]
PLACEBOS = [f"{column}_shuffled" for column in ADDED]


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


def build_added(run):
    """4.2'nin dokuz varyantı: farklar, eşli bootstrap aralıkları ve kat kat farklar."""
    extra = run["listings"][ADDED].astype("string").fillna("missing")
    rng = np.random.default_rng(SEED)
    for column in ADDED:
        extra[f"{column}_shuffled"] = extra[column].to_numpy()[rng.permutation(len(run["listings"]))]
    with_extra = run["table"].join(extra)
    variants = {}
    for column in ADDED:
        variants[column] = [column]
        variants[f"{column}_shuffled"] = [f"{column}_shuffled"]
    variants["all_four"] = ADDED
    price, base_price, base_metrics = run["price"], run["base_price"], run["base_metrics"]
    added_price = {name: np.expm1(cache.load_or_run(model.oof_lightgbm, with_extra, run["cv"], added=columns)[
        "pred_log"]) for name, columns in variants.items()}
    boot = cache.load_or_run(model.paired_bootstrap, price, base_price, added_price, n_resamples=N_RESAMPLES,
                             seed=SEED)
    rows, by_fold = {}, {}
    for name, pred in added_price.items():
        metrics = model.price_metrics(price, pred)
        rmse_lo, rmse_hi = np.percentile(boot[name]["rmse"], [2.5, 97.5])
        mape_lo, mape_hi = np.percentile(boot[name]["mape"], [2.5, 97.5])
        rows[name] = {"rmse": metrics["rmse"], "mape": metrics["mape"],
                      "d_rmse": metrics["rmse"] - base_metrics["rmse"], "d_rmse_lo": rmse_lo, "d_rmse_hi": rmse_hi,
                      "d_mape": metrics["mape"] - base_metrics["mape"], "d_mape_lo": mape_lo, "d_mape_hi": mape_hi}
        for k, (_, valid) in enumerate(run["cv"], 1):
            new, old = model.price_metrics(price[valid], pred[valid]), model.price_metrics(price[valid],
                                                                                            base_price[valid])
            by_fold[name, k] = {"d_rmse": new["rmse"] - old["rmse"], "d_mape": new["mape"] - old["mape"]}
    return {"table": pd.DataFrame(rows).T, "by_fold": pd.DataFrame(by_fold).T.unstack().reindex(list(variants))}


@pytest.fixture(scope="module")
def run():
    return build_run()


@pytest.fixture(scope="module")
def lofo(run):
    return build_lofo(run)


@pytest.fixture(scope="module")
def added(run):
    return build_added(run)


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
def test_early_stopping_is_only_slightly_optimistic(run):
    price, base, base_price, base_metrics = run["price"], run["base"], run["base_price"], run["base_metrics"]
    nested = cache.load_or_run(early_stop.nested_oof, run["table"], run["cv"])            # 1.5
    nested_price = np.expm1(nested["pred_log"])
    inner = nested["inner_trees"]
    assert all(len(counts) == 4 for counts in inner)                                      # dört ağaç sayısı
    assert nested["trees"] == [int(np.median(counts)) for counts in inner]                # medyan, buçuk aşağı
    without, own = np.array(nested["trees"]), np.array(base["trees"])
    assert (without < own).sum() >= 3                                                     # çoğu katta küçük
    spread = np.array([max(counts) - min(counts) for counts in inner])
    assert np.median(spread) > 40 and spread.max() > 100                                  # iç koşumlarda geniş oynuyor
    nested_metrics = model.price_metrics(price, nested_price)
    for name in ERRORS:                                                                   # neredeyse aynı
        assert abs(nested_metrics[name] / base_metrics[name] - 1) < 0.01, name
    assert abs(nested_metrics["r2"] - base_metrics["r2"]) < 0.001
    assert all(nested_metrics[name] > base_metrics[name] for name in ["mae", "rmse", "mape"])   # temel koşum iyi
    boot = model.paired_bootstrap(price, base_price, {"nested": nested_price}, N_RESAMPLES, SEED)["nested"]
    assert np.percentile(boot["rmse"], 2.5) > 0 and np.percentile(boot["mape"], 2.5) > 0      # sıfırı dışlıyor
    d_mape = nested_metrics["mape"] - base_metrics["mape"]
    assert 0.002 < d_mape < 0.02                                                          # son hane (0,01) büyüklüğünde
    assert nested_metrics["medae"] < base_metrics["medae"]                                # MedAE ters yönde
    fold_gap = [abs(model.price_metrics(price[valid], nested_price[valid])["mape"]
                    - model.price_metrics(price[valid], base_price[valid])["mape"]) for _, valid in run["cv"]]
    assert np.abs(without - own).max() >= 20 and max(fold_gap) < 0.03                     # onlarca ağaç, aynı hata
    assert d_mape / base_metrics["mape"] < 0.005                                          # anlamlı ölçüde iyimser değil
    assert (nested_metrics["rmse"] - base_metrics["rmse"]) / base_metrics["rmse"] < 0.005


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
def test_lofo_reading(run, lofo, added):
    for measure in ["d_rmse", "d_mape"]:                                                  # 4.1: iki ölçüde de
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
    lower = lofo.iloc[len(lofo) // 2:]                                                    # alt yarı ve plasebolar
    for measure in ["d_rmse", "d_mape"]:
        placebo = added["table"].loc[PLACEBOS, measure].astype(float).abs()
        assert lower[measure].abs().max() < 2 * placebo.max(), measure
        assert 0.5 < lower[measure].abs().median() / placebo.median() < 2, measure


@pytest.mark.data
def test_four_raw_columns(run, added):
    table, by_fold = added["table"], added["by_fold"]                                     # 4.2
    assert (table.loc[PLACEBOS, ["d_rmse", "d_mape"]] > 0).all().all()                    # plasebolar iki ölçüde artıda
    above_mape, above_rmse = (table.loc[PLACEBOS, "d_mape_lo"] > 0).sum(), (table.loc[PLACEBOS, "d_rmse_lo"] > 0).sum()
    assert above_mape == len(PLACEBOS) and 1 <= above_rmse < above_mape                   # MAPE'de dördü, RMSE'de kısmı
    assert table.loc[PLACEBOS, "d_mape"].max() < 0.05                                     # küçük bedel
    assert table.loc[PLACEBOS, "d_rmse"].max() < 0.01 * run["base_metrics"]["rmse"]
    color = table.loc["kb_color"]
    assert color["d_mape_hi"] < 0 and (by_fold["d_mape"].loc["kb_color"] < 0).all()      # renk: beş katın beşinde
    assert table.at["kb_color_shuffled", "d_mape"] > 0                                    # plasebosu ters yönde
    assert color["d_rmse_lo"] < 0 < color["d_rmse_hi"]                                    # RMSE'de değişiklik yok
    assert (by_fold["d_rmse"].loc["kb_color"] > 0).any() and (by_fold["d_rmse"].loc["kb_color"] < 0).any()
    assert -color["d_mape"] < 0.015 * run["base_metrics"]["mape"]                         # kazanç küçük
    for column in ["kb_seller_type", "kb_trade_available", "gb_warranty_status"]:         # aralık sıfırı içeriyor
        assert table.at[column, "d_rmse_lo"] < 0 < table.at[column, "d_rmse_hi"], column
        assert table.at[column, "d_mape_lo"] < 0 < table.at[column, "d_mape_hi"], column
    trade = by_fold["d_mape"].loc["kb_trade_available"]
    assert (trade > 0).all() and (trade < 0.05).all()                                     # takas: her katta artıda
    four = table.loc["all_four"]                                                          # dördü birlikte ≈ renk
    assert abs(four["d_mape"] - color["d_mape"]) < 0.01
    assert (table.loc[ADDED, "d_mape"] - four["d_mape"]).abs().idxmin() == "kb_color"
    assert four["d_mape_hi"] < 0 and four["d_rmse_lo"] < 0 < four["d_rmse_hi"]
    assert abs(four["d_rmse"] - color["d_rmse"]) < 0.5 * (color["d_rmse_hi"] - color["d_rmse_lo"])


@pytest.mark.data
def test_final_model(run):
    final_trees = int(np.median(run["base"]["trees"]))                                    # 5
    final = cache.load_or_run(model.fit_final, run["table"], final_trees)
    assert final.booster_.num_trees() == final_trees == sorted(run["base"]["trees"])[2]   # ortadaki ağaç sayısı
    assert list(final.feature_name_) == list(run["X_train"].columns)                      # bir katın kolonları
    assert column_kinds(final.feature_name_, run["categorical"]).tolist() == column_kinds(
        run["X_train"].columns, run["categorical"]).tolist()
