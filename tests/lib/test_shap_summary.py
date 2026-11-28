"""
test_shap_summary.py
notebooks/lib/shap_summary.py uydurma katkılarla: grup önemi işaretli toplamdan (zıt işaretli üyeler birbirini
götürür) ve gruplar kalemleri tam bir kez kapsamazsa durur; pencere adımları 100 bin başına; bir kalemin katkısının
kendi kolonuna bağlılığı; örnek ilanın kuralı (alt medyan) ve eşitlikte durması; şelale tahminde biter, arı kovanı her
kalemi çizer. Gerçek veri okunmaz.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from lib import shap_summary


def test_group_importance_uses_the_signed_sum():
    values = pd.DataFrame({"a": [1.0, -1.0, 2.0, -2.0], "b": [-1.0, 1.0, -2.0, 2.0], "c": [0.5, -0.5, 0.5, -0.5]})
    out = shap_summary.group_importance(values, {"ab": ["a", "b"], "c": ["c"]})
    assert out.loc["ab", "value"] == 0 and out.loc["c", "value"] == 0.5           # zıt işaretli üyeler götürür
    assert np.abs(values[["a", "b"]]).mean().sum() == 3                          # üye toplamı götürmezdi
    assert list(out.index) == ["c", "ab"] and out["share"].sum() == pytest.approx(100)
    with pytest.raises(ValueError, match="tam bir kez"):
        shap_summary.group_importance(values, {"ab": ["a", "b"]})
    with pytest.raises(ValueError, match="tam bir kez"):
        shap_summary.group_importance(values, {"ab": ["a", "b"], "bc": ["b", "c"]})
    sums = shap_summary.group_sums(values, {"ab": ["a", "b"], "c": ["c"]})
    assert sums["ab"].tolist() == [0, 0, 0, 0] and list(sums.columns) == ["ab", "c"]


def test_window_steps_per_100k():
    x = np.r_[np.arange(0, 100_000, 1000), np.arange(100_000, 200_000, 1000), np.nan]
    contribution = -0.1 * np.nan_to_num(x) / 1e5                             # log ölçekte 100.000'de -0,1
    table, steps = shap_summary.window_steps(x, contribution, [(0, 100_000), (100_000, 300_000)])
    assert table["n"].tolist() == [100, 100] and table["centre"].tolist() == [49_500, 149_500]   # boş x sayılmaz
    assert steps["drop_per_100k"].iloc[0] == pytest.approx((1 - np.exp(-0.1)) * 100)
    with pytest.raises(ValueError, match="boş pencere"):
        shap_summary.window_steps(x, contribution, [(0, 10), (500_000, 600_000)])


def test_own_share_follows_the_items_own_column():
    rng = np.random.default_rng(0)
    own, other = rng.choice(["a", "b", "c"], 3000), rng.choice(["x", "y"], 3000)
    contribution = pd.Series(own).map({"a": -1.0, "b": 0.0, "c": 1.0}).to_numpy() + rng.normal(0, 0.01, 3000)
    assert shap_summary.own_share(contribution, own) > 0.99
    assert shap_summary.own_share(contribution, other) < 0.01                  # başka bir kolona bağlı değil
    x = rng.uniform(0, 100, 3000)
    x[:10] = np.nan                                                              # boş değer ayrı grup
    assert shap_summary.own_share(-0.01 * np.nan_to_num(x), x) > 0.99           # sayısal kolon dilimlerle
    assert np.isnan(shap_summary.own_share(np.zeros(5), ["a"] * 5))


def test_median_listing_rule():
    assert shap_summary.median_listing([5.0, 1.0, 3.0, 2.0]) == 3                  # çift: ortadaki ikiden küçüğü
    assert shap_summary.median_listing([3.0, 1.0, 2.0]) == 2                       # tek: ortadaki
    with pytest.raises(ValueError, match="birden çok"):
        shap_summary.median_listing([1.0, 2.0, 2.0, 3.0])


def test_waterfall_ends_at_the_prediction_and_beeswarm_draws_every_item():
    contributions = pd.Series({"a": 0.5, "b": -0.2, "c": 0.05, "d": -0.01})
    fig, ax = plt.subplots()
    drawn = shap_summary.waterfall(ax, 10.0, contributions, {k: k.upper() for k in contributions.index}, shown=2)
    assert drawn["label"].tolist() == ["A", "B", "kalan 2 kalem"]
    assert drawn["value"].iloc[-1] == pytest.approx(0.04)
    assert drawn["start"].iloc[-1] + drawn["value"].iloc[-1] == pytest.approx(10.0 + contributions.sum())
    plt.close(fig)
    rng = np.random.default_rng(0)
    values = pd.DataFrame(rng.normal(size=(200, 3)), columns=["x", "y", "z"])
    colour = pd.DataFrame({"x": rng.uniform(size=200), "y": np.nan, "z": rng.uniform(size=200)})
    fig, ax = plt.subplots()
    image = shap_summary.beeswarm(ax, values, colour, ["X", "Y", "Z"], seed=1)
    assert image is not None and [t.get_text() for t in ax.get_yticklabels()] == ["X", "Y", "Z"]
    plt.close(fig)
