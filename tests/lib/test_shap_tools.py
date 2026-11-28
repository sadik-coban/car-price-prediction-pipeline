"""
test_shap_tools.py
notebooks/lib/shap_tools.py küçük, uydurma ilanlarla: adın SVD kolonları her ilanda işaretli toplanır, tanınmayan kolon
ve eksik kalem durdurur; kat dışı SHAP temel koşumun tahminini bit bit verir (model.base_oof dahil), farklı bir
tahminde durur, her ilanı kendi kat modeli açıklar ve taban + katkılar tahmini verir; katkılar shap kütüphanesinin
TreeExplainer'ıyla aynı (LightGBM ve CatBoost); son tahmin modeli ve iki CatBoost bütün ilanlarda kendi tahminlerini
açıklar.
Gerçek veri ve data/cache okunmaz; eğitimler birkaç yüz satırlık.
"""
import lightgbm as lgb
import numpy as np
import pytest
import shap
from catboost import CatBoostRegressor, Pool

from lib import cache, data, folds, model, shap_tools
from test_model import made_up


@pytest.fixture(scope="module")
def table():
    return made_up(400, seed=3)


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """Önbellek geçici bir klasörde, uydurma bir veritabanı dosyasıyla (gerçek veri ve data/cache okunmaz)."""
    db = tmp_path / "cars.duckdb"
    db.write_bytes(b"made-up database")
    monkeypatch.setattr(cache, "DB_PATH", db)
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "cache")
    return tmp_path


def test_items_sum_the_name_columns_per_listing():
    columns = data.CAT + data.NUM + ["model_0", "model_1", "series_0"]
    contributions = np.arange(2 * len(columns), dtype=float).reshape(2, -1)
    out = shap_tools.items(contributions, columns)
    assert list(out.columns) == shap_tools.ITEMS
    assert np.allclose(out["model"], contributions[:, -3] + contributions[:, -2])
    assert out["series"].tolist() == contributions[:, -1].tolist()
    assert np.allclose(out.sum(axis=1), contributions.sum(axis=1))           # toplam korunur
    with pytest.raises(ValueError, match="tanınmayan"):
        shap_tools.items(contributions, columns[:-1] + ["kb_color"])
    with pytest.raises(ValueError, match="olmayan kalem"):
        shap_tools.items(contributions[:, :-1], columns[:-1])                # seri adı yok


def test_oof_shap_is_the_base_run_and_adds_up(table, sandbox):
    cv = folds.make_folds(len(table))
    base = model.oof_lightgbm(table, cv)
    out = shap_tools.oof_shap(table, cv, base["pred_log"])
    assert np.array_equal(out["pred_log"], base["pred_log"]) and out["trees"] == base["trees"]
    assert np.allclose(out["values"].sum(axis=1) + out["base"], out["pred_log"], atol=1e-9)
    assert out["additivity"] < shap_tools.ADDITIVITY_TOL
    for k, (_, valid) in enumerate(cv, 1):                                    # her katın tek tabanı, kendi modelinden
        assert (out["fold"][valid] == k).all() and len(set(out["base"][valid])) == 1
    assert len(set(out["base"])) == folds.N_FOLDS
    listings = table.assign(description_text="")                             # model.base_oof aynı tahmini verir
    assert np.array_equal(out["pred_log"], model.base_oof(listings)["pred_log"].to_numpy())
    with pytest.raises(ValueError, match="temel koşumun"):
        shap_tools.oof_shap(table, cv, base["pred_log"] + 1e-12)


def test_contributions_are_shap_treeexplainer(table):
    """Katkılar shap kütüphanesinin TreeExplainer'ıyla aynı: LightGBM'de erken durdurulmuş kat modeli, CatBoost'ta."""
    cv = folds.make_folds(len(table))
    base = model.oof_lightgbm(table, cv)
    out = shap_tools.oof_shap(table, cv, base["pred_log"])
    train, valid = cv[0]
    y = np.log1p(table["price"].to_numpy())
    X_train, X_valid, categorical = model.fold_matrices(table, train, valid)
    regressor = lgb.LGBMRegressor(**model.LGB_PARAMS)
    regressor.fit(X_train, y[train], categorical_feature=categorical, eval_X=(X_valid,), eval_y=(y[valid],),
                  callbacks=[lgb.early_stopping(model.EARLY_STOP, verbose=False)])
    explainer = shap.TreeExplainer(regressor)
    from_shap = shap_tools.items(explainer.shap_values(X_valid), list(X_valid.columns))
    assert np.allclose(from_shap.to_numpy(), out["values"].iloc[valid].to_numpy(), rtol=0, atol=1e-12)
    assert np.allclose(explainer.expected_value, out["base"][valid])
    positions = [X_train.columns.get_loc(c) for c in categorical]
    catboost = CatBoostRegressor(**{**model.CB_PARAMS, "iterations": 50}).fit(Pool(X_train, y[train],
                                                                                  cat_features=positions))
    pool = Pool(X_valid, cat_features=positions)
    own = catboost.get_feature_importance(pool, type="ShapValues", thread_count=1)[:, :-1]
    assert np.allclose(shap.TreeExplainer(catboost).shap_values(pool), own, rtol=0, atol=1e-10)


def test_final_models_explain_their_own_predictions(table, sandbox, monkeypatch):
    monkeypatch.setitem(model.CB_PARAMS, "iterations", 50)          # sınanan özellikler tur sayısına bağlı değil
    table = table.assign(series=table["series"] + " Serisi")       # CatBoost'un iki kelimelik sözlüğü boş kalmasın
    every = np.arange(len(table))
    X, _, _ = model.fold_matrices(table, every, every)
    lightgbm = shap_tools.final_lightgbm_shap(table, 30)
    assert np.array_equal(lightgbm["pred_log"], model.fit_final(table, 30).predict(X))
    assert len(list((sandbox / "cache").glob("fit_final-*.pkl"))) == 1      # son tahmin modeli önbellekten
    for out in (lightgbm, shap_tools.final_catboost_shap(table), shap_tools.final_catboost_native_shap(table)):
        assert list(out["values"].columns) == shap_tools.ITEMS and len(out["values"]) == len(table)
        assert np.allclose(out["values"].sum(axis=1) + out["base"], out["pred_log"], atol=1e-6)
        assert out["additivity"] < shap_tools.ADDITIVITY_TOL
    assert list(lightgbm["abs_mean"].index) == list(X.columns)
