"""
test_early_stop.py
notebooks/lib/early_stop.py küçük, uydurma ilanlarla: iç içe koşumda her katın ağaç sayısı öteki katların kendi
içindeki çapraz koşumundan gelen sayıların medyanı; katın tahmini, eğitim kısmının tamamıyla bu ağaç sayısıyla ve erken
durdurmasız eğitilen modelden; puanlanan katın fiyatları o katın ne ağaç sayısını ne tahminini değiştirir.
Gerçek veri ve data/cache okunmaz; eğitimler birkaç yüz satırlık.
"""
import lightgbm as lgb
import numpy as np
import pytest

from lib import early_stop, folds, model
from test_model import made_up


@pytest.fixture(scope="module")
def table():
    return made_up()


@pytest.fixture(scope="module")
def cv_folds(table):
    return folds.make_folds(len(table))


@pytest.fixture(scope="module")
def run(table, cv_folds):
    return early_stop.nested_oof(table, cv_folds)


def test_tree_count_is_the_median_of_the_inner_runs(table, cv_folds, run):
    train, _ = cv_folds[0]
    inner = [(np.setdiff1d(train, stop), stop) for _, stop in cv_folds[1:]]
    assert run["inner_trees"][0] == model.oof_lightgbm(table, inner)["trees"]     # öteki dört katın çapraz koşumu
    assert [len(counts) for counts in run["inner_trees"]] == [folds.N_FOLDS - 1] * folds.N_FOLDS
    assert run["trees"] == [int(np.median(counts)) for counts in run["inner_trees"]]


def test_fold_is_predicted_by_a_model_trained_on_its_whole_training_part(table, cv_folds, run):
    train, valid = cv_folds[2]
    X_train, X_valid, categorical = model.fold_matrices(table, train, valid)
    regressor = lgb.LGBMRegressor(**{**model.LGB_PARAMS, "n_estimators": run["trees"][2]})
    regressor.fit(X_train, np.log1p(table["price"].to_numpy(dtype=float))[train], categorical_feature=categorical)
    assert regressor.booster_.num_trees() == run["trees"][2]                      # erken durdurma yok
    assert np.array_equal(run["pred_log"][valid], regressor.predict(X_valid))


def test_scored_fold_prices_reach_neither_its_tree_count_nor_its_prediction(table, cv_folds, run):
    _, valid = cv_folds[0]
    changed = table.copy()
    changed.loc[changed.index[valid], "price"] *= 3
    again = early_stop.nested_oof(changed, cv_folds)
    assert again["inner_trees"][0] == run["inner_trees"][0] and again["trees"][0] == run["trees"][0]
    assert np.array_equal(again["pred_log"][valid], run["pred_log"][valid])
    assert not np.array_equal(again["pred_log"], run["pred_log"])        # öteki katlar o fiyatları eğitimde görür
    base, base_again = model.oof_lightgbm(table, cv_folds), model.oof_lightgbm(changed, cv_folds)
    assert not np.array_equal(base["pred_log"][valid], base_again["pred_log"][valid]) \
        or base["trees"][0] != base_again["trees"][0]                    # temel koşumda kat kendi durma turunu seçer
