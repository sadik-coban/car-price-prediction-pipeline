"""
SHAP katkılarının özetleri ve iki grafik (5. defter): grup önemi (işaretli toplam), grup toplamları, pencereler arasında
katkının değişimi, bir kalemin katkısının kendi kolonuna bağlılığı, örnek ilanın seçim kuralı, arı kovanı ve şelale
grafikleri. Ağır hesap yok; katkılar
lib/shap_tools.py'den gelir. Ayrı bir modülde durur: burada bir değişiklik shap_tools'un önbellek kayıtlarını
geçersiz kılmaz.
Modülü import etmek hiçbir dosya okumaz, yazmaz.
"""
import numpy as np
import pandas as pd


def group_importance(values, groups):
    """
    Grup başına ortalama |işaretli toplam|: her ilanda grubun üyelerinin katkıları toplanır, sonra toplamın mutlak
    değerinin ortalaması alınır; pay, bu değerlerin toplamına oranı (%). groups: {grup: [kalem, ...]}; her kalem tam
    bir gruba girmeli, yoksa durur. Döndürür: grup başına "value" ve "share", büyükten küçüğe.
    """
    members = [item for group in groups.values() for item in group]
    if sorted(members) != sorted(values.columns):
        raise ValueError("gruplar kalemleri tam bir kez kapsamıyor")
    value = pd.Series({group: float(np.abs(values[group_items].sum(axis=1)).mean())
                       for group, group_items in groups.items()})
    table = pd.DataFrame({"value": value, "share": 100 * value / value.sum()})
    return table.sort_values("value", ascending=False, kind="stable")


def group_sums(values, groups):
    """Her ilanda grubun üyelerinin katkılarının toplamı. Döndürür: ilan başına grup tablosu (groups sırasıyla)."""
    return pd.DataFrame({group: values[group_items].sum(axis=1) for group, group_items in groups.items()})


def window_steps(x, contribution, windows):
    """
    Pencereler arasında katkının değişimi. Her pencerede (alt <= x < üst; boş x sayılmaz) ilan sayısı, merkez
    (penceredeki x'in medyanı) ve katkının medyanı; ardışık iki pencere arasında tahminin yüzde düşüşü, merkezler
    arasındaki her 100.000 birim için: (1 - e^(medyan farkı)) · 100 / (merkez farkı / 100.000). Boş pencere durdurur.
    Döndürür: (pencere tablosu, adım tablosu).
    """
    x, contribution = np.asarray(x, dtype=float), np.asarray(contribution, dtype=float)
    rows = {}
    for low, high in windows:
        inside = np.isfinite(x) & (x >= low) & (x < high)
        if not inside.any():
            raise ValueError(f"boş pencere: {low}-{high}")
        rows[low, high] = {"n": int(inside.sum()), "centre": float(np.median(x[inside])),
                           "median": float(np.median(contribution[inside]))}
    table = pd.DataFrame(rows).T
    steps = pd.DataFrame({"from": table["centre"].to_numpy()[:-1], "to": table["centre"].to_numpy()[1:],
                          "drop_per_100k": (1 - np.exp(np.diff(table["median"].to_numpy()))) * 100
                          / (np.diff(table["centre"].to_numpy()) / 1e5)})
    return table, steps


def own_share(contribution, column, bins=20):
    """
    Bir kalemin katkısının kendi kolonuna ne kadar bağlı olduğu: katkının ilanlar arasındaki varyansının, kolonun
    değerlerine göre gruplanınca grup ortalamalarıyla açıklanan payı (eta kare, 0-1). Sayısal kolon önce bins eşit
    sayılı dilime bölünür (boş değer ayrı grup). Katkı her ilanda aynıysa NaN. Döndürür: sayı.
    """
    contribution = pd.Series(np.asarray(contribution, dtype=float))
    column = pd.Series(np.asarray(column))
    missing = column.isna().to_numpy()
    if pd.api.types.is_numeric_dtype(column):
        column = pd.qcut(column.rank(method="first"), bins, labels=False)
    groups = np.where(missing, "missing", column.astype(object).astype(str).to_numpy())
    total = ((contribution - contribution.mean()) ** 2).sum()
    if total == 0:
        return float("nan")
    means = contribution.groupby(groups).transform("mean")
    return float(((means - contribution.mean()) ** 2).sum() / total)


def median_listing(abs_error):
    """
    Örnek ilanın kuralı: ilanlar hataya göre sıralanınca ortadaki ilan (ilan sayısı çiftse ortadaki iki ilandan hatası
    küçük olanı, alt medyan). Bu değeri taşıyan birden çok ilan varsa durur (seçim satır sırasına kalmasın).
    Döndürür: ilanın konumu.
    """
    abs_error = np.asarray(abs_error, dtype=float)
    order = np.argsort(abs_error, kind="stable")
    chosen = int(order[(len(order) - 1) // 2])
    if (abs_error == abs_error[chosen]).sum() > 1:
        raise ValueError("ortadaki hata değerini birden çok ilan taşıyor; seçim satır sırasına kalırdı")
    return chosen


def beeswarm(ax, values, colour, labels, seed):
    """
    Arı kovanı grafiği: her satır bir kalem, her nokta bir ilan; x katkı, dikey dağılım o katkının yakınındaki ilan
    yoğunluğuyla orantılı (rastgele, tohumlu). colour: kalem başına 0-1 arası renk değeri (öznitelik değerinin ilanlar
    içindeki sırası) ya da NaN (gri). values ve colour aynı kolonlu tablolar; labels gösterilen adlar.
    Döndürür: renk ölçeği için son renkli nokta kümesi.
    """
    rng = np.random.default_rng(seed)
    image = None
    for row, item in enumerate(values.columns):
        x = values[item].to_numpy(dtype=float)
        counts, edges = np.histogram(x, bins=100)
        density = counts[np.clip(np.digitize(x, edges) - 1, 0, len(counts) - 1)] / counts.max()
        y = row + rng.uniform(-0.4, 0.4, len(x)) * density
        c = colour[item].to_numpy(dtype=float)
        known = np.isfinite(c)
        ax.scatter(x[~known], y[~known], s=1.5, color="0.65", linewidths=0, rasterized=True)
        if known.any():
            image = ax.scatter(x[known], y[known], s=1.5, c=c[known], cmap="coolwarm", vmin=0, vmax=1,
                               linewidths=0, rasterized=True)
    ax.set_yticks(range(len(values.columns)), labels)
    ax.invert_yaxis()
    ax.axvline(0, color="0.3", lw=0.8)
    return image


def waterfall(ax, base, contributions, labels, shown):
    """
    Tek bir ilanın şelalesi, log ölçekte: tabandan başlar, katkılar büyükten küçüğe |katkıya| göre birer çubuk (artı
    kırmızı, eksi mavi; yanında çarpanı e^katkı), en büyük shown kalemden sonrakiler tek çubukta; kesikli çizgi taban,
    düz çizgi tahmin. contributions: kalem başına katkı (seri); labels: kalem başına gösterilen ad.
    Döndürür: çizilen satırlar (ad, başlangıç, katkı) tablosu.
    """
    ordered = contributions.reindex(contributions.abs().sort_values(ascending=False, kind="stable").index)
    rows = [(labels[item], float(value)) for item, value in ordered.iloc[:shown].items()]
    rest = ordered.iloc[shown:]
    if len(rest):
        rows.append((f"kalan {len(rest)} kalem", float(rest.sum())))
    ends = float(base) + np.cumsum([0.0] + [value for _, value in rows])
    pad = 0.015 * (ends.max() - ends.min())
    drawn = []
    for i, (label, value) in enumerate(rows):
        ax.barh(i, value, left=ends[i], color="tab:red" if value > 0 else "tab:blue", height=0.6)
        ax.text(ends[i + 1] + (pad if value > 0 else -pad), i, f"×{np.exp(value):.3f}", va="center",
                ha="left" if value > 0 else "right", fontsize=8)
        drawn.append((label, ends[i], value))
    ax.axvline(base, color="0.4", ls="--", lw=0.8)
    ax.axvline(ends[-1], color="black", lw=0.8)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.invert_yaxis()
    ax.margins(x=0.15)
    return pd.DataFrame(drawn, columns=["label", "start", "value"])
