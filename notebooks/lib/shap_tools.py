"""
SHAP: tahmin modelinin bir tahmini öznitelikler arasında nasıl paylaştırdığı (5. defter). Katkılar ağaç modellerinin
kendi TreeSHAP'inden gelir: LightGBM'de predict(..., pred_contrib=True), CatBoost'ta get_feature_importance(
type="ShapValues"). shap kütüphanesinin TreeExplainer'ı bu iki tahmin modelinde (varsayılan tree_path_dependent
kipinde) aynı fonksiyonları çağırır; tests/lib/test_shap_tools.py ikisinin aynı sayıları verdiğini sınar.
Katkılar log(1 + fiyat) ölçeğinde: taban değer + katkıların toplamı = log tahmin. Araç modeli ve seri adının SVD
kolonlarının katkısı her ilanda işaretli olarak toplanır ("model" ve "series" kalemleri); öteki her öznitelik kendi
kolonudur. Yöntem eski zincirin analysis/shap/ betiklerinden; kod bu defter için yeniden yazıldı.
Modülü import etmek hiçbir dosya okumaz, yazmaz.
"""
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from lib import cache, data, model

ITEMS = data.CAT + data.NUM + data.TEXT       # kalemler: kategorikler, sayısallar, iki adın SVD toplamı
ADDITIVITY_TOL = 1e-6                         # taban + katkılar ile tahmin arasındaki en büyük fark (log puan)
_SVD_COLUMN = re.compile(rf"^({'|'.join(data.TEXT)})_\d+$")


def item_of(column):
    """Bir matris kolonunun kalemi: adın SVD kolonu (model_3, series_0 ...) adın kendisi, öteki kolon kendi adı."""
    found = _SVD_COLUMN.match(column)
    if found:
        return found.group(1)
    if column not in data.CAT + data.NUM:
        raise ValueError(f"tanınmayan matris kolonu: {column}")
    return column


def items(contributions, columns):
    """
    Matris kolonlarının katkılarını kalemlere toplar: adın SVD kolonları her ilanda işaretli olarak toplanır, öteki
    kolonlar olduğu gibi kalır. contributions: ilan × kolon dizisi (taban kolonu olmadan). Döndürür: ilan başına
    kalem tablosu, kolonları ITEMS sırasıyla; matriste olmayan bir kalem ya da tanınmayan kolon durdurur.
    """
    contributions = np.asarray(contributions, dtype=float)
    keys = np.array([item_of(c) for c in columns])
    missing = [item for item in ITEMS if item not in keys]
    if missing:
        raise ValueError(f"matriste olmayan kalem: {missing}")
    return pd.DataFrame({item: contributions[:, keys == item].sum(axis=1) for item in ITEMS})


def _check_additivity(contrib, pred_log):
    """Taban + katkılar ile tahmin arasındaki en büyük fark; ADDITIVITY_TOL'u aşarsa durur."""
    gap = float(np.abs(contrib.sum(axis=1) - np.asarray(pred_log, dtype=float)).max())
    if gap > ADDITIVITY_TOL:
        raise ValueError(f"taban + katkılar tahmini vermiyor: en büyük fark {gap:.3g}")
    return gap


def oof_shap(table, cv_folds, expected_log):
    """
    Kat dışı SHAP. Temel koşumun (model.oof_lightgbm) beş kat modeli aynı matrislerle (model.fold_matrices) ve aynı
    ayarlarla (model.LGB_PARAMS, model.EARLY_STOP) yeniden kurulur; her kat modeli yalnız kendi doğrulama kısmını
    açıklar, yani her ilanı onu eğitimde görmemiş tahmin modeli açıklar. expected_log: temel koşumun kat dışı log
    tahminleri (model.base_oof). Yeniden kurulan tahminler bunlarla bit bit aynı değilse, katların kolonları
    farklıysa ya da taban + katkılar tahmini vermiyorsa durur.
    Döndürür: {"values": ilan başına kalem katkıları (items), "base": ilanın kat modelinin taban değeri,
    "pred_log": kat dışı log tahmin, "fold": kat (1-5), "trees": kat başına ağaç sayısı, "abs_mean": matris kolonu
    başına bütün ilanlarda ortalama |katkı|, "additivity": en büyük |taban + katkılar - tahmin|}.
    """
    y = np.log1p(table["price"].to_numpy(dtype=float))
    n = len(table)
    pred, base, fold = np.zeros(n), np.zeros(n), np.zeros(n, dtype=int)
    values, trees, columns, abs_sum, additivity = pd.DataFrame(0.0, index=range(n), columns=ITEMS), [], None, 0, 0.0
    for k, (train, valid) in enumerate(cv_folds, 1):
        X_train, X_valid, categorical = model.fold_matrices(table, train, valid)
        regressor = lgb.LGBMRegressor(**model.LGB_PARAMS)
        regressor.fit(X_train, y[train], categorical_feature=categorical, eval_X=(X_valid,), eval_y=(y[valid],),
                      callbacks=[lgb.early_stopping(model.EARLY_STOP, verbose=False)])
        pred[valid] = regressor.predict(X_valid)
        trees.append(int(regressor.best_iteration_ or model.LGB_PARAMS["n_estimators"]))
        contrib = regressor.predict(X_valid, pred_contrib=True)
        if columns is None:
            columns = list(X_valid.columns)
        elif list(X_valid.columns) != columns:
            raise ValueError(f"{k}. katın matris kolonları öteki katlardan farklı")
        additivity = max(additivity, _check_additivity(contrib, pred[valid]))
        values.iloc[valid] = items(contrib[:, :-1], columns).to_numpy()
        base[valid], fold[valid] = contrib[:, -1], k
        abs_sum = abs_sum + np.abs(contrib[:, :-1]).sum(axis=0)
    if not np.array_equal(pred, np.asarray(expected_log, dtype=float)):
        gap = float(np.abs(pred - np.asarray(expected_log, dtype=float)).max())
        raise ValueError(f"yeniden kurulan kat modelleri temel koşumun tahminini vermiyor: en büyük fark {gap:.3g}")
    return {"values": values, "base": base, "pred_log": pred, "fold": fold, "trees": trees,
            "abs_mean": pd.Series(abs_sum / n, index=columns), "additivity": additivity}


def _explained(contrib, pred_log, columns, item_columns=None):
    """Bütün ilanlarda açıklanan bir son tahmin modelinin sonucu (oof_shap'ın sözlüğünün kat dışı olmayan hâli)."""
    gap = _check_additivity(contrib, pred_log)
    values = (pd.DataFrame(contrib[:, :-1], columns=columns)[item_columns] if item_columns is not None
              else items(contrib[:, :-1], columns))
    return {"values": values.reset_index(drop=True), "base": float(contrib[0, -1]),
            "pred_log": np.asarray(pred_log, dtype=float),
            "abs_mean": pd.Series(np.abs(contrib[:, :-1]).mean(axis=0), index=columns), "additivity": gap}


def final_lightgbm_shap(table, trees):
    """
    Son tahmin modelinin (model.fit_final; 3. defterin kaydı, önbellekten) SHAP'i, bütün ilanlarda; matris son tahmin
    modelininki (kodlar ve SVD bütün ilanlardan). Döndürür: {"values", "base", "pred_log", "abs_mean",
    "additivity"}; anlamları oof_shap'takiyle aynı, taban tek sayı.
    """
    final = cache.load_or_run(model.fit_final, table, trees)
    every = np.arange(len(table))
    X, _, _ = model.fold_matrices(table, every, every)
    return _explained(final.predict(X, pred_contrib=True), final.predict(X), list(X.columns))


def final_catboost_shap(table):
    """
    CatBoost, aynı matrislerde (3. defter, 2.5), bütün ilanlarla: matris son tahmin modelininki, kategorikler
    CatBoost'a kategorik olarak bildirilir, model.CB_PARAMS ile. SHAP CatBoost'un kendi ShapValues'ı, tek iş
    parçacığında. Döndürür: final_lightgbm_shap'ınkiyle aynı sözlük.
    """
    every = np.arange(len(table))
    X, _, categorical = model.fold_matrices(table, every, every)
    pool = Pool(X, np.log1p(table["price"].to_numpy(dtype=float)),
                cat_features=[X.columns.get_loc(c) for c in categorical])
    regressor = CatBoostRegressor(**model.CB_PARAMS)
    regressor.fit(pool)
    contrib = regressor.get_feature_importance(pool, type="ShapValues", thread_count=1)
    return _explained(contrib, regressor.predict(pool), list(X.columns))


def final_catboost_native_shap(table):
    """
    CatBoost, kendi metin işleyişiyle (3. defter, 2.5), bütün ilanlarla: ham öznitelikler (data.FEATURES),
    kategorikler kategorik, araç modeli ve seri adı metin özniteliği olarak; model.CB_PARAMS ile. SHAP CatBoost'un
    kendi ShapValues'ı, tek iş parçacığında; araç modeli ve seri adı birer kolon. Döndürür: final_lightgbm_shap'ınkiyle
    aynı sözlük. Sınır (5. defter, 5.2): bu tahmin modelinde kategorik ve metin kolonlarının katkıları kendi
    kolonlarının değerlerini izlemiyor ve aynı eğitim ayrı süreçlerde iki ayrı dağılım veriyor (tahminler bit bit aynı);
    sayısal kalemler her iki durumda da kendi kolonlarını izliyor.
    """
    X = table[data.FEATURES].reset_index(drop=True)
    pool = Pool(X, np.log1p(table["price"].to_numpy(dtype=float)),
                cat_features=[X.columns.get_loc(c) for c in data.CAT],
                text_features=[X.columns.get_loc(c) for c in data.TEXT])
    regressor = CatBoostRegressor(**model.CB_PARAMS)
    regressor.fit(pool)
    contrib = regressor.get_feature_importance(pool, type="ShapValues", thread_count=1)
    return _explained(contrib, regressor.predict(pool), list(X.columns), item_columns=ITEMS)
