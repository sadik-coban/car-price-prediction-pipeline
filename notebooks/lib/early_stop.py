"""
Erken durdurmanın iyimserliği: ağaç sayısı puanlanan kata bakılmadan seçilen kat dışı koşum (3. defter 1.5, 4. defter
3.8). Temel koşumda (model.oof_lightgbm) durma turunu puanlanan katın kendisi seçer; buradaki koşum aynı katlarda, aynı
matrislerle ve aynı ayarlarla çalışır, yalnız ağaç sayısını katın dışından seçer. İki koşumun farkı, erken durdurmanın
kat dışı hataya kattığı iyimserliğin ölçüsüdür. Ayrı bir modülde durur: model.py'deki her değişiklik bütün ağır
kayıtları geçersiz kılar.
Modülü import etmek hiçbir dosya okumaz, yazmaz.
"""
import lightgbm as lgb
import numpy as np

from lib import model


def nested_oof(table, cv_folds):
    """
    İç içe kat dışı koşum. Her kat için: katın eğitim kısmını oluşturan öteki katlar kendi içinde çapraz koşulur (her
    biri sırayla durdurma katı olur, kalanlarla eğitilen LightGBM onda erken durur; model.oof_lightgbm); bu ağaç
    sayılarının medyanı alınır (int(np.median), son tahmin modelinin kuralı); sonra LightGBM katın bütün eğitim
    kısmıyla, bu ağaç sayısıyla ve erken durdurmasız eğitilir ve katı tahmin eder. Puanlanan katın fiyatı ne ağaçlara
    ne ağaç sayısına girer. table: data.FEATURES ve price kolonları; cv_folds: (eğitim, doğrulama) konum çiftleri.
    Döndürür: {"pred_log": kat dışı log tahminler, "trees": kat başına kullanılan ağaç sayısı,
    "inner_trees": kat başına iç koşumların seçtiği ağaç sayıları}.
    """
    y = np.log1p(table["price"].to_numpy(dtype=float))
    pred, trees, inner_trees = np.zeros(len(table)), [], []
    for k, (train, valid) in enumerate(cv_folds):
        inner = [(np.setdiff1d(train, stop), stop) for j, (_, stop) in enumerate(cv_folds) if j != k]
        counts = model.oof_lightgbm(table, inner)["trees"]
        X_train, X_valid, categorical = model.fold_matrices(table, train, valid)
        regressor = lgb.LGBMRegressor(**{**model.LGB_PARAMS, "n_estimators": int(np.median(counts))})
        regressor.fit(X_train, y[train], categorical_feature=categorical)
        pred[valid] = regressor.predict(X_valid)
        inner_trees.append(counts)
        trees.append(int(np.median(counts)))
    return {"pred_log": pred, "trees": trees, "inner_trees": inner_trees}
