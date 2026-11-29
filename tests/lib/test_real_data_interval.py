"""
test_real_data_interval.py
4. defterin metnindeki nitel cümleler, gerçek veride (data işareti). Hesaplar defterdeki hücrelerle aynı; ağır adımlar
defterle aynı çağrılarla önbellekten okunur, kayıt yoksa koşar (birkaç dakika). Defterin başlık sayıları
(tests/baselines/) tek tek sayıları korur; bu testler tabloların okunuşunu korur: sıra, yön ve "yakın / uzak".
  - 1: hataların çoğu küçük; artık iki yönde eşit sınırlı değil; %20 tanımıyla fazla tahmin, 1,2 katla eksik tahmin
    daha sık; yüzde hata ucuzdan pahalıya küçülür, ₺ hata büyür; ₺ artığın ortalaması artıda, medyanı ekside;
    kalibrasyon doğrusu köşegende.
  - 2: büyük hata emsal azaldıkça sıklaşır ve 20 ilandan sonra düşmez; kesim oranında 18'de sıçrama yok; yaşlı
    araçların oranı her hücre kovasında yüksek, F/S'nin farkı kovalar içinde daralır ama kapanmaz; en büyük 100 ₺
    hatasındaki eksik tahmin sayısı simetrik karşılaştırmanın aralığında; motor kuralı.
  - 3: iki kol bütün ilanlarda hedefte; tek pay ucuz çeyrekte ve emsalsizde kaçırır; ölçek modeli her çeyrekte, her
    emsal kovasında ve her araç türünde hedefe yakın; gruplarda kapsama ve binom aralıkları (tek payın sapmaları
    rastlantıdan büyük; ölçek modeli görmediği eksenlerde büyük açıkları daraltır, kapatmaz); payın dağılımı; s emsal
    arttıkça azalır; fiyat kayınca dar aralık önce eskir; erken durdurmanın aralığa etkisi yok denecek kadar küçük.
  - 4: isabet olasılığı her dilimde kalibre; "10'da N"de gerçekleşen N ile artar ve N/10'un üstünde.
  - 5: işlenmiş örnekler.
  - 6: ileri testte hata, aralık ve isabet olasılığı.
  - 7: açıklamalı koşum; MAPE farkının bootstrap aralığı sıfırı dışlar, RMSE farkınınki içerir.
"""
import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.proportion import proportion_confint

from lib import cache, data, early_stop, errors, folds, forward, free_text, interval, model, spec_rule

ARMS = ["single", "scale"]
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]
SIZE_BINS = ["1", "2_4", "5_19", "20_99", "100_plus"]
SIZE_EDGES = [0, 1, 4, 19, 99, np.inf]
COMP_BINS = ["0", "1_4", "5_19", "20_plus"]
TARGET = 100 * interval.LEVEL
SEED = 42


def build_run():
    """Defterin ilanları, kat dışı tahminleri, hataları ve iki aralık kolu (Kurulum, 1.2, 1.3, 3.1-3.3)."""
    listings = data.add_features(data.load_rows())
    table = listings[data.FEATURES + ["price"]]
    cv = folds.make_folds(len(table))
    oof = model.base_oof(listings)
    price = listings["price"].to_numpy(dtype=float)
    pred = np.clip(oof["pred_price"].to_numpy(), 0, errors.PRICE_CAP)
    fold = oof["fold"].to_numpy()
    resid = errors.residual_pct(price, pred)
    log_pred = np.log1p(pred)
    log_err = np.abs(np.log1p(price) - log_pred)
    cells = listings["model"].astype(str) + "|" + listings["gb_year"].astype(str)
    comparables = interval.other_fold_counts(cells, fold)
    q_single = interval.cross_single_q(log_err, fold)
    scale = cache.load_or_run(interval.cross_scale, table, log_err, log_pred, comparables, fold)
    r = {"single": q_single, "scale": scale["r"]}
    return {"listings": listings, "table": table, "cv": cv, "oof": oof, "price": price, "pred": pred, "fold": fold,
            "resid": resid, "abs_resid": np.abs(resid), "large": errors.large_error(resid), "log_pred": log_pred,
            "log_err": log_err, "comparables": comparables, "scale": scale, "r": r,
            "k": interval.conformal_quantile(scale["scores"]),
            "covered": {arm: interval.inside(price, pred, r[arm]) for arm in ARMS},
            "arms": pd.DataFrame({arm: interval.arm_summary(price, pred, r[arm], comparables == 0) for arm in ARMS}).T,
            "quarter": pd.qcut(pred, 4, labels=QUARTERS).astype(str),
            "hit": log_err <= np.log1p(interval.WITHIN), "age": listings["vehicle_age"].to_numpy()}


def build_ahead(run):
    """İleri testin kümeleri, koşumu ve iki kolun payları (6. bölüm)."""
    rows = data.add_features(data.load_rows(latest_only=False))
    train, test, _, _ = forward.split(rows)
    cell_of = lambda frame: frame["model"].astype(str) + "|" + frame["gb_year"].astype(str)   # noqa: E731
    ahead = cache.load_or_run(forward.forward_run, train[data.FEATURES + ["price"]], test[data.FEATURES],
                              cell_of(train), cell_of(test))
    train_pred = np.clip(np.expm1(ahead["train_pred_log"]), 0, errors.PRICE_CAP)
    train_log_err = np.abs(np.log1p(train["price"].to_numpy(dtype=float)) - np.log1p(train_pred))
    test_price = test["price"].to_numpy(dtype=float)
    test_pred = np.clip(np.expm1(ahead["test_pred_log"]), 0, errors.PRICE_CAP)
    r = {"single": np.full(len(test), interval.conformal_quantile(train_log_err)),
         "scale": interval.conformal_quantile(ahead["scores"]) * ahead["test_s"]}
    position = pd.Series(np.arange(len(run["listings"])), index=run["listings"]["ad_id"].to_numpy())
    return {"test": test, "ahead": ahead, "train_pred": train_pred, "price": test_price, "pred": test_pred, "r": r,
            "no_comparable": ahead["test_comparables"] == 0,
            "covered": {arm: interval.inside(test_price, test_pred, r[arm]) for arm in ARMS},
            "same": position.loc[test["ad_id"].to_numpy()].to_numpy()}


@pytest.fixture(scope="module")
def run():
    return build_run()


@pytest.fixture(scope="module")
def ahead(run):
    return build_ahead(run)


def size_bins(listings):
    """İlanın (araç modeli, model yılı) hücresinin büyüklük kovası (2.2)."""
    cell_size = listings.groupby(["model", "gb_year"])["price"].transform("size").to_numpy()
    return pd.cut(cell_size, SIZE_EDGES, labels=SIZE_BINS).astype(str)


def group_coverage(axes, covered, min_group=200, joint=0.95):
    """
    Her eksenin en az min_group ilanlı her grubunda iki kolun kapsaması (%) ve Wilson aralığının iki ucu (3.4).
    Aralığın düzeyi 1 - (1 - joint) / grup sayısı: grupların aralıkları birlikte joint güvenle tutar.
    """
    masks = {}
    for axis, groups in axes.items():
        groups = np.asarray(groups, dtype=str)
        for value in pd.unique(groups):
            if (groups == value).sum() >= min_group:
                masks[axis, value] = groups == value
    out = {}
    for key, mask in masks.items():
        out[key] = {"n": mask.sum()}
        for arm in ARMS:
            low, high = proportion_confint(covered[arm][mask].sum(), mask.sum(), alpha=(1 - joint) / len(masks),
                                           method="wilson")
            out[key].update({arm: 100 * covered[arm][mask].mean(), f"{arm}_low": 100 * low, f"{arm}_high": 100 * high})
    return pd.DataFrame(out).T


def coverage_axes(listings):
    """3.4'ün eksenleri: (s'nin girdisi olanlar, s'nin görmedikleri)."""
    fifths = lambda v: pd.qcut(v.fillna(-1).rank(method="first"), 5, labels=False).astype(str)   # noqa: E731
    labelled = lambda v: v.astype("string").fillna("missing").astype(str)                        # noqa: E731
    series_n = listings["series"].map(listings["series"].value_counts())
    city = listings["location"].astype(str).str.split(",").str[-1].str.strip()
    seen = {"age": pd.cut(listings["vehicle_age"], [-1, 3, 7, 12, 18, 25, 99]).astype(str),
            "mileage": fifths(listings["gb_mileage"]), "power": fifths(listings["power_hp_val"]),
            "segment": listings["segment"], "fuel": listings["kb_fuel"], "transmission": listings["kb_transmission"],
            "body_type": listings["kb_body_type"], "heavy_damage": labelled(listings["is_heavy_damaged"]),
            "changed_parts": pd.cut(listings["count_changed"].fillna(0), [-1, 0, 1, 3, 99]).astype(str),
            "series_listings": pd.cut(series_n, [0, 20, 100, 500, np.inf]).astype(str)}
    unseen = {"seller_type": labelled(listings["kb_seller_type"]),
              "city": city.where(city.isin(city.value_counts().index[:8]), "rest"),
              "colour": labelled(listings["kb_color"]), "warranty": labelled(listings["gb_warranty_status"]),
              "first_owner": labelled(listings["gb_is_first_owner"]),
              "trade_in": labelled(listings["kb_trade_available"]),
              "damage_record": pd.cut(listings["tramer_fee"].fillna(-1), [-2, -0.5, 0, 20_000, 100_000, np.inf]
                                      ).astype(str)}
    return seen, unseen


@pytest.mark.data
def test_residuals_are_mostly_small_and_not_tilted_by_price_level(run):
    price, pred, resid, abs_resid = run["price"], run["pred"], run["resid"], run["abs_resid"]
    assert abs(resid.mean()) < 1                                          # 1.1: ortalama sıfıra çok yakın
    assert resid.min() < -100                                             # tahmin ilan fiyatının iki katını aşıyor
    log_price = np.log1p(price)
    r2_log = 1 - ((log_price - run["log_pred"]) ** 2).sum() / ((log_price - log_price.mean()) ** 2).sum()
    assert r2_log < model.price_metrics(price, pred)["r2"]
    assert (abs_resid <= 5).mean() > 0.5 and (abs_resid <= 10).mean() > 0.78 and run["large"].mean() < 0.06   # 1.2
    assert abs_resid.mean() > 1.2 * np.median(abs_resid)
    assert resid.max() < 100 and -resid.min() > 2 * resid.max()
    over, under = (run["large"] & (resid < 0)).sum(), (run["large"] & (resid > 0)).sum()
    assert over > 1.5 * under                                             # %20 tanımıyla fazla tahmin belirgin sık
    assert (pred / price > 1.2).sum() == over and (price / pred > 1.2).sum() > over   # aynı oranla eksik biraz sık
    gap = price - pred                                                    # 1.3
    by_quarter = pd.DataFrame({"quarter": run["quarter"], "abs_resid": abs_resid, "gap": gap, "abs_gap": np.abs(gap)}
                              ).groupby("quarter").agg(median_abs_resid=("abs_resid", "median"),
                                                       lira=("abs_gap", "sum"), mean_abs_gap=("abs_gap", "mean"),
                                                       mean_gap=("gap", "mean"), median_gap=("gap", "median"))
    assert by_quarter["median_abs_resid"].is_monotonic_decreasing
    assert by_quarter["mean_abs_gap"].idxmax() == "Q4" and by_quarter["lira"].idxmax() == "Q4"
    assert (by_quarter["mean_gap"] > 0).all() and (by_quarter["median_gap"] < 0).all()
    slope, intercept = np.polyfit(pred, price, 1)
    assert abs(slope - 1) < 0.01 and abs(intercept) < 0.001 * np.median(price)


@pytest.mark.data
def test_large_errors_follow_comparables_age_and_segment(run):
    listings, large, resid, age = run["listings"], run["large"], run["resid"], run["age"]
    flags = pd.DataFrame({"bin": size_bins(listings), "large": large, "over": large & (resid < 0),
                          "under": large & (resid > 0)})
    by_cell = 100 * flags.groupby("bin")[["large", "over", "under"]].mean().reindex(SIZE_BINS)          # 2.2
    for column in ["large", "over", "under"]:
        assert by_cell[column].iloc[:4].is_monotonic_decreasing
    assert abs(by_cell.at["20_99", "large"] - by_cell.at["100_plus", "large"]) < 0.5      # 20'den sonra düşmüyor
    per_model = pd.DataFrame({"model": listings["model"].to_numpy(), "abs_resid": run["abs_resid"]}).groupby("model")[
        "abs_resid"].agg(n="size", median="median")
    per_model["bin"] = pd.cut(per_model["n"], SIZE_EDGES, labels=SIZE_BINS).astype(str)
    buckets = per_model.groupby("bin")["median"].agg(["median", "std"]).reindex(SIZE_BINS)
    assert buckets["median"].iloc[:2].min() > 1.5 * buckets["median"].iloc[3:].max()
    assert buckets["std"].iloc[:2].min() > 2 * buckets["std"].iloc[3:].max()              # azda dağınık, çokta yakın
    ratio = pd.Series({t: large[age >= t].mean() / large[age < t].mean() for t in range(8, int(age.max()) + 1)})  # 2.3
    assert ratio.idxmax() == 8 and ratio.loc[13:].max() / ratio.loc[13:].min() < 1.35
    assert abs(ratio[18] - ratio[17]) < 0.5 and abs(ratio[19] - ratio[18]) < 0.5          # 18'de sıçrama yok
    by_age = pd.DataFrame({"age": age, "large": large}).groupby("age")["large"].agg(["size", "mean"])
    by_age = by_age[by_age["size"] >= 200]
    assert by_age["mean"].corr(pd.Series(by_age.index, index=by_age.index), method="spearman") > 0.9
    old, f_s = age >= 18, listings["segment"].isin(["F", "S"]).to_numpy()
    overall = large[f_s].mean() / large[~f_s].mean()
    assert overall > 3 and (flags.loc[f_s, "bin"].isin(SIZE_BINS[:3])).all()              # F/S hep 20'den az ilanlı
    rate = lambda mask: flags[mask].groupby("bin")["large"].mean().reindex(SIZE_BINS)     # noqa: E731
    assert (rate(old) > 1.5 * rate(~old)).all()                                           # yaşlı: her kovada yüksek
    within = (rate(f_s) / rate(~f_s)).iloc[:3]
    assert (within > 1.5).all() and (within < overall).all()                              # daralıyor, kapanmıyor
    top = errors.top_lira(run["price"], run["pred"], 100)                                 # 2.4
    under = int((run["price"][top] > run["pred"][top]).sum())
    symmetric = errors.symmetric_under_counts(run["price"], run["pred"], 100, n_draws=200, seed=SEED)
    assert under > 50 and (run["quarter"] == "Q4")[top].sum() > 50 and symmetric.mean() > 50
    assert np.percentile(symmetric, 2.5) <= under <= np.percentile(symmetric, 97.5)
    from_name = np.array([data.resolve_segment(s, m)[1] != "series_map"
                          for s, m in zip(listings["series"], listings["model"])])
    assert from_name.mean() < 0.02 and from_name[run["quarter"] == "Q4"].mean() < 0.05
    assert from_name[top].mean() > 5 * from_name[run["quarter"] == "Q4"].mean()
    spec_off, blind = (mask.to_numpy() for mask in spec_rule.spec_outliers(listings))     # 2.5
    assert spec_off.mean() < 0.005 and blind.sum() > 10 * spec_off.sum()
    assert np.median(run["abs_resid"][spec_off]) > 2 * np.median(run["abs_resid"][~spec_off])
    assert large[spec_off].mean() > 0.25


@pytest.mark.data
def test_scale_model_holds_where_the_single_margin_misses(run):
    arms, covered, comparables = run["arms"], run["covered"], run["comparables"]
    assert (arms["coverage"] - TARGET).abs().max() < 0.5                                  # 3.3: iki kol hedefte
    comp_bin = pd.cut(comparables, [-1, 0, 4, 19, np.inf], labels=COMP_BINS).astype(str)
    frame = pd.DataFrame({"quarter": run["quarter"], "comp": comp_bin,
                          **{arm: 100 * covered[arm] for arm in ARMS},
                          "width": interval.width_pct(run["pred"], run["r"]["scale"])})
    by_quarter, by_comp = frame.groupby("quarter"), frame.groupby("comp")
    assert by_quarter["single"].mean()["Q1"] < 85 and by_quarter["single"].mean()["Q4"] > 93
    assert by_comp["single"].mean()["0"] < 80 and by_comp["single"].mean()["20_plus"] > 91
    assert (by_quarter["scale"].mean() - TARGET).abs().max() < 1.5
    assert (by_comp["scale"].mean() - TARGET).abs().max() < 1.5
    assert by_quarter["width"].median().is_monotonic_decreasing                           # ucuzda geniş, pahalıda dar
    assert arms.at["scale", "width_median"] < arms.at["single", "width_median"] - 2
    assert abs(arms.at["scale", "width_mean"] - arms.at["single", "width_mean"]) < 2
    assert arms.at["scale", "interval_score"] < 0.95 * arms.at["single", "interval_score"]
    seen, unseen = coverage_axes(run["listings"])                                         # 3.4
    in_groups, out_groups = group_coverage(seen, covered), group_coverage(unseen, covered)
    deviation = (in_groups[ARMS] - TARGET).abs()
    assert (deviation["single"] >= 5).sum() >= 10 and deviation["scale"].max() < 5
    far = deviation["scale"].sort_values(ascending=False).index[:2]
    assert {("segment", "F")} <= set(far) and all(axis in ("segment", "changed_parts") for axis, _ in far)
    assert in_groups.loc[list(far), "n"].max() < 1000                                     # ikisi de küçük
    outside = pd.DataFrame({arm: (in_groups[f"{arm}_low"] > TARGET) | (in_groups[f"{arm}_high"] < TARGET)
                            for arm in ARMS})
    assert outside.loc[deviation["single"] >= 5, "single"].all()          # tek payın sapmaları rastlantı değil
    assert not outside["scale"].any()                                     # ölçekte hiçbir grubun aralığı dışlamıyor
    below = out_groups[ARMS] - arms["coverage"]
    counts = (below <= -3).sum()
    assert (counts >= 1).all() and (counts <= 10).all() and counts["scale"] < counts["single"]
    interval_below = pd.DataFrame({arm: out_groups[f"{arm}_high"] < arms.at[arm, "coverage"] for arm in ARMS})
    assert interval_below.loc[below["single"] <= -3, "single"].all()      # tek payda hepsinin aralığı da altta
    large = [("seller_type", "Sahibinden"), ("warranty", "missing"), ("trade_in", "missing")]
    assert (below.loc[large, "single"] <= -3).all() and out_groups.loc[large, "n"].min() > 5000
    scale_low = below.index[below["scale"] <= -3]
    assert out_groups.loc[scale_low, "n"].max() < 1000                    # ölçekte altta kalanların hepsi küçük
    sure = set(scale_low[interval_below.loc[scale_low, "scale"]])
    assert sure == {("first_owner", "True"), ("colour", "Kırmızı")} and len(sure) < len(scale_low)
    assert not interval_below.loc[list(sure), "single"].any()             # bu ikisi tek payda altta değil
    worst = below.idxmin()
    assert worst["single"][0] == "colour" and worst["scale"] == ("first_owner", "True")
    assert interval_below.at[worst["single"], "single"] and interval_below.at[worst["scale"], "scale"]
    assert out_groups.loc[[worst["single"], worst["scale"]], "n"].max() < 500 and len(out_groups) > 30
    assert (below.loc[large, "scale"] > 0.5 * below.loc[large, "single"]).all()           # açık belirgin daralıyor
    assert (below.loc[large, "scale"] < 0).all()                                          # ama kapanmıyor
    assert interval_below.loc[large[:2], "scale"].all() and not interval_below.at[large[2], "scale"]


@pytest.mark.data
def test_margin_distribution_profiles_and_level_shift(run):
    price, pred, r, covered = run["price"], run["pred"], run["r"], run["covered"]
    width = interval.width_pct(pred, r["scale"])                                          # 3.5
    assert (r["scale"] < r["single"]).mean() > 0.5 and np.median(r["scale"]) < np.median(r["single"])
    assert np.percentile(width, 99) > 50 > np.percentile(width, 95)
    served_scale = cache.load_or_run(interval.fit_scale_all, run["table"], run["log_err"], run["log_pred"],
                                     run["comparables"])
    rows = np.arange(len(price))
    X, _, _ = interval.scale_matrices(run["table"], rows, rows, run["log_pred"], run["comparables"])
    s_at = pd.Series({g: interval.predict_scale(served_scale, X.assign(**{interval.COMPARABLES: g})).mean()
                      for g in [0, 1, 2, 5, 10, 20, 50, 100, 200]})
    assert s_at.is_monotonic_decreasing and s_at[0] - s_at[5] > 3 * (s_at[20] - s_at[200])
    listings, age, quarter = run["listings"], run["age"], run["quarter"]                  # 3.6
    top_km = pd.qcut(listings["gb_mileage"].rank(method="first"), 5, labels=False).to_numpy() == 4
    profiles = {"age_0_3": age <= 3, "age_4_7": (age >= 4) & (age <= 7), "age_8_12": (age >= 8) & (age <= 12),
                "age_13_18": (age >= 13) & (age <= 18), "age_19_plus": age >= 19,
                "no_comparable": run["comparables"] == 0, "comparables_20_plus": run["comparables"] >= 20,
                "cheapest_quarter": quarter == "Q1", "dearest_quarter": quarter == "Q4", "top_mileage_fifth": top_km,
                "heavy_damaged": listings["is_heavy_damaged"].to_numpy() == 1,
                "segment_f": listings["segment"].to_numpy() == "F"}
    table = pd.DataFrame({name: {"single": 100 * covered["single"][mask].mean(),
                                 "scale": 100 * covered["scale"][mask].mean(), "r": np.median(r["scale"][mask]),
                                 "hit_predicted": 100 * run["scale"]["p"][mask].mean(),
                                 "hit_observed": 100 * run["hit"][mask].mean()} for name, mask in profiles.items()}).T
    assert table["single"].max() - table["single"].min() > 25 and table.loc[["age_0_3", "age_4_7"], "single"].min() > 95
    low = ["age_19_plus", "no_comparable", "cheapest_quarter", "top_mileage_fifth", "heavy_damaged", "segment_f"]
    assert table.loc[low, "single"].max() < 85
    assert (table["scale"] - TARGET).abs().max() < 4 and (table["scale"] - TARGET).abs().idxmax() == "segment_f"
    assert table.at["age_0_3", "r"] < table.at["age_13_18", "r"] < table.at["age_19_plus", "r"]
    assert table.at["dearest_quarter", "r"] < table.at["cheapest_quarter", "r"]
    assert table.at["comparables_20_plus", "r"] < table.at["no_comparable", "r"]
    assert (table["hit_predicted"] - table["hit_observed"]).abs().max() < 4
    narrow = pd.qcut(pd.Series(r["scale"]).rank(method="first"), 5, labels=False).to_numpy() == 0     # 3.7
    shifted = {}
    for shift in [0, 2, 5, 10]:
        moved = price * (1 + shift / 100)
        inside = {arm: interval.inside(moved, pred, r[arm]) for arm in ARMS}
        shifted[shift] = {**{arm: inside[arm].mean() for arm in ARMS}, "narrow_scale": inside["scale"][narrow].mean(),
                          "narrow_single": inside["single"][narrow].mean(),
                          "hit": (np.abs(np.log1p(moved) - run["log_pred"]) <= np.log1p(interval.WITHIN)).mean()}
    shifted = pd.DataFrame(shifted).T
    assert all(shifted[column].is_monotonic_decreasing for column in shifted)
    drop = shifted.loc[0] - shifted.loc[10]
    assert drop["narrow_scale"] > drop["scale"] > drop["single"] > drop["narrow_single"]


@pytest.mark.data
def test_early_stopping_does_not_move_the_interval(run):
    price, fold = run["price"], run["fold"]                                               # 3.8
    nested = cache.load_or_run(early_stop.nested_oof, run["table"], run["cv"])
    pred = np.clip(np.expm1(nested["pred_log"]), 0, errors.PRICE_CAP)
    log_pred = np.log1p(pred)
    log_err = np.abs(np.log1p(price) - log_pred)
    scale = cache.load_or_run(interval.cross_scale, run["table"], log_err, log_pred, run["comparables"], fold)
    assert interval.conformal_quantile(scale["scores"]) == pytest.approx(run["k"], rel=0.005)
    assert interval.conformal_quantile(log_err) == pytest.approx(interval.conformal_quantile(run["log_err"]), rel=0.005)
    recalibrated = {"single": interval.cross_single_q(log_err, fold), "scale": scale["r"]}
    for arm in ARMS:
        today = 100 * run["covered"][arm].mean()
        assert abs(100 * interval.inside(price, pred, recalibrated[arm]).mean() - today) < 0.1
        assert abs(100 * interval.inside(price, pred, run["r"][arm]).mean() - today) < 0.1
        assert abs(100 * interval.inside(price, pred, run["r"][arm]).mean() - TARGET) < 0.5


@pytest.mark.data
def test_hit_probability_is_calibrated_out_of_fold(run):
    reliability = interval.reliability(run["scale"]["p"], run["hit"])                     # 4
    deciles = reliability["deciles"]
    assert (deciles["predicted"] - deciles["observed"]).abs().max() < 3
    assert abs(reliability["mean_predicted"] - reliability["mean_observed"]) < 0.5
    assert deciles["observed"].iloc[-1] - deciles["observed"].iloc[0] > 30 and reliability["skill_pct"] > 5
    by_shown = reliability["by_shown"]
    assert by_shown["observed"].is_monotonic_increasing
    assert (by_shown["observed"] > 10 * by_shown.index.to_numpy()).all()                  # aşağı yuvarlama ihtiyatlı


@pytest.mark.data
def test_served_examples(run):
    listings, table = run["listings"], run["table"]                                       # 5
    counts = {(str(m), int(a)): int(n) for (m, a), n in listings.groupby(["model", "vehicle_age"]).size().items()}
    served_scale = cache.load_or_run(interval.fit_scale_all, table, run["log_err"], run["log_pred"],
                                     run["comparables"])
    trees = cache.load_or_run(model.oof_lightgbm, table, run["cv"])["trees"]
    final = cache.load_or_run(model.fit_final, table, int(np.median(trees)))
    rows = np.arange(len(table))
    X_final, _, _ = model.fold_matrices(table, rows, rows)
    final_log = np.clip(final.predict(X_final), 0, np.log1p(errors.PRICE_CAP))
    cell_n = np.array([counts[str(m), int(a)] for m, a in zip(listings["model"], listings["vehicle_age"])])
    full = np.flatnonzero(cell_n >= 100)
    car = table.iloc[[full[np.argmax(final_log[full])]]][data.FEATURES].reset_index(drop=True)
    seen_ages = {a for m, a in counts if m == car.at[0, "model"]}
    older = next(a for a in range(int(car.at[0, "vehicle_age"]) + 1, 200) if a not in seen_ages)
    cars = pd.concat([car, car.assign(vehicle_age=float(older)), car.assign(model=car["model"].str[:-1]),
                      car.assign(kb_fuel=car["kb_body_type"])], ignore_index=True)
    cars.index = ["many", "none", "typo", "unseen"]
    got = interval.served_examples(final, served_scale, run["k"], np.sort(run["scale"]["scores"]), table, cars, counts)
    assert got.at["many", "comparables"] >= 100 and got.at["many", "hit_pct"] > 80
    assert got.at["none", "comparables"] == 0 and got.at["none", "s"] > 2 * got.at["many", "s"]
    assert got.at["none", "hit_pct"] < 50 and got.at["none", "price"] != got.at["many", "price"]
    assert got.at["typo", "comparables"] == 0 and got.at["typo", "s"] > 1.5 * got.at["many", "s"]
    assert got.at["unseen", "comparables"] == got.at["many", "comparables"]
    assert got.at["unseen", "price"] == pytest.approx(got.at["many", "price"], rel=0.01)
    assert got.at["unseen", "s"] == pytest.approx(got.at["many", "s"], rel=0.02)


@pytest.mark.data
def test_forward_test_reading(run, ahead):
    price, pred, r, covered = ahead["price"], ahead["pred"], ahead["r"], ahead["covered"]
    forward_ape = np.abs(price - np.expm1(ahead["ahead"]["test_pred_log"])) / price * 100             # 6.1
    same = ahead["same"]
    oof_ape = np.abs(run["price"][same] - run["oof"]["pred_price"].to_numpy()[same]) / run["price"][same] * 100
    assert forward_ape.mean() > oof_ape.mean() > run["abs_resid"].mean()
    assert forward_ape.mean() - oof_ape.mean() > oof_ape.mean() - run["abs_resid"].mean()   # büyük kısım kurulumdan
    draws = forward.cluster_bootstrap(ahead["test"]["model"], [forward_ape, oof_ape], n_boot=1000, seed=SEED)
    assert np.percentile(draws[:, 0] - draws[:, 1], 2.5) > 0 and forward_ape.mean() - oof_ape.mean() < 0.5
    arms = pd.DataFrame({arm: interval.arm_summary(price, pred, r[arm], ahead["no_comparable"]) for arm in ARMS}).T
    assert ((arms["coverage"] > TARGET - 6) & (arms["coverage"] < TARGET - 1)).all()                  # 6.2
    assert (arms["missed_above"] > 2 * arms["missed_below"]).all()
    assert 0 < arms.at["single", "coverage"] - arms.at["scale", "coverage"] < 2
    assert arms.at["single", "coverage_no_comparable"] < 75
    assert abs(arms.at["scale", "coverage_no_comparable"] - TARGET) < 3
    assert arms.at["scale", "interval_score"] < 0.95 * arms.at["single", "interval_score"]
    quarter = np.searchsorted(np.quantile(ahead["train_pred"], [0.25, 0.5, 0.75]), pred, side="left")
    fifth = pd.qcut(pd.Series(r["scale"]).rank(method="first"), 5, labels=False).to_numpy()
    by_quarter = pd.DataFrame({arm: 100 * covered[arm] for arm in ARMS}).groupby(quarter).mean()
    by_fifth = pd.DataFrame({arm: 100 * covered[arm] for arm in ARMS}).groupby(fifth).mean()
    assert by_quarter.at[0, "single"] < 80 and by_quarter.at[3, "single"] > 92
    assert by_quarter["scale"].max() - by_quarter["scale"].min() < 1.5
    assert by_fifth["single"].is_monotonic_decreasing
    assert (by_fifth["scale"] < TARGET).all() and by_fifth["scale"].max() - by_fifth["scale"].min() < 5
    assert by_fifth.at[0, "scale"] < by_fifth.at[4, "scale"]                              # en dar, en genişten düşük
    signed = np.log1p(price) - np.log1p(pred)                                             # 6.3
    assert signed.mean() > 0 and np.median(signed) > 0
    reliability = interval.reliability(interval.p_within(np.sort(ahead["ahead"]["scores"]), ahead["ahead"]["test_s"]),
                                       np.abs(signed) <= np.log1p(interval.WITHIN))
    assert 2 < reliability["mean_predicted"] - reliability["mean_observed"] < 6
    deciles = reliability["deciles"]
    assert (deciles["observed"].iloc[1:] < deciles["predicted"].iloc[1:]).all()           # en alt dilim dışında altta
    assert reliability["skill_pct"] > 5
    by_shown = reliability["by_shown"]
    by_shown = by_shown[by_shown["n"] >= 100]
    assert by_shown["observed"].is_monotonic_increasing


@pytest.mark.data
def test_description_run_gains_a_little(run):
    listings, price = run["listings"], run["price"]                                       # 7
    text_run = cache.load_or_run(free_text.oof_with_description, run["table"], free_text.descriptions(listings),
                                 run["cv"])
    base_log = run["oof"]["pred_log"].to_numpy()
    log_price = np.log1p(price)
    log_r2 = lambda p: 1 - ((log_price - p) ** 2).sum() / ((log_price - log_price.mean()) ** 2).sum()   # noqa: E731
    base = model.price_metrics(price, np.expm1(base_log))
    text = model.price_metrics(price, np.expm1(text_run["pred_log"]))
    assert log_r2(text_run["pred_log"]) > log_r2(base_log) and text["mape"] < base["mape"] and text["mae"] < base["mae"]
    assert (log_r2(text_run["pred_log"]) - log_r2(base_log)) / (1 - log_r2(base_log)) < 0.05
    assert base["mape"] - text["mape"] < 0.2
    for _, valid in run["cv"]:
        assert (model.price_metrics(price[valid], np.expm1(text_run["pred_log"][valid]))["mape"]
                < model.price_metrics(price[valid], np.expm1(base_log[valid]))["mape"])
    boot = model.paired_bootstrap(price, np.expm1(base_log), {"text": np.expm1(text_run["pred_log"])}, 2000, SEED)
    assert np.percentile(boot["text"]["mape"], 97.5) < 0                                  # MAPE: aralık sıfırı dışlar
    rmse_low, rmse_high = np.percentile(boot["text"]["rmse"], [2.5, 97.5])
    assert rmse_low < 0 < rmse_high and text["rmse"] < base["rmse"]                       # RMSE: aralık sıfırı içerir
    base_trees = cache.load_or_run(model.oof_lightgbm, run["table"], run["cv"])["trees"]
    assert sum(t > b for t, b in zip(text_run["trees"], base_trees)) >= 3                 # çoğu katta daha geç
