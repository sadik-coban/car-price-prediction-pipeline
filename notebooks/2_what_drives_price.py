# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 2. Fiyatı ne belirliyor
#
# **Bu defter.** İlan fiyatı aracın hangi özellikleriyle birlikte değişiyor? Önce tahmin modelinin özniteliklerinin
# birbirine ne kadar bağlı olduğuna ve segmentin nereden geldiğine bakıyoruz. Sonra hedefin, yani fiyatın dağılımına
# ve ham fiyatın segmente, kasa tipine, yaşa, kilometreye ve markaya göre nasıl değiştiğine. Son bölüm hedonik
# regresyonla, aracın kimliği sabitken durumunun ve motorunun fiyatla ilişkisini ölçüyor. Bu defterde tahmin modeli
# eğitilmez, yalnız doğrusal regresyonlar kurulur; her sayı her koşumda yeniden hesaplanır.
#
# | bölüm | soru |
# |---|---|
# | Kurulum ve veri | Hangi ilanlarla çalışıyoruz? |
# | 1. Öznitelikler birbirine nasıl bağlı | Hangi kolon ötekini belirliyor, hangi sayısal kolonlar birlikte değişiyor? |
# | 2. Segment | Segment nasıl türetiliyor, seri ve segmente göre fiyat nasıl dağılıyor? |
# | 3. Hedef: fiyat | Fiyat nasıl dağılıyor, tahmin modeli neden log fiyatı hedef alıyor? |
# | 4. Piyasa | Ham fiyat segmente, kasa tipine, yaşa, km'ye ve markaya göre nasıl değişiyor? |
# | 5. Hedonik regresyon | Fiyatı ne kadar kimlik, ne kadar durum açıklıyor; kimlik sabitken durum ve motor ne diyor? |
# | Özet | Defterin gösterdikleri |
# | Başlık sayıları | Defterin sayıları, hesaplandıkları bölümle, tek tabloda |
#
# Defter hiçbir dosya yazmaz; veritabanını yalnız okur. İlan numaraları (`ad_id`) ve satıcıların yazdığı metinler
# hiçbir çıktıda gösterilmez. Sonuçların sayıları metinde yazılmaz, hücre çıktılarında görünür; metin neye
# bakılacağını ve ne görüldüğünü söyler.

# %% [markdown]
# > **Terimler** (araç modeli, tahmin modeli, ilan, öznitelik ve model yılı 1. defterdeki anlamıyla)
# >
# > - **log fiyat**: log(1 + fiyat). Log ölçekte bir fark, fiyatta yüzde bir farka karşılık gelir.
# > - **kimlik**: aracın ne olduğu. Kaba hâli segment, marka, yakıt ve vites; ince hâli araç modelinin adı.
# > - **durum**: aracın hâli: yaş, kilometre, ağır hasar kaydı, boyalı ve değişen parça sayısı.
# > - **hedonik regresyon**: log fiyatı aracın özelliklerine bağlayan doğrusal regresyon. Burada fiyat tahmini için
# >   değil, öteki özellikler sabitken bir özelliğin fiyatla ilişkisini ölçmek için kurulur.
# > - **kat dışı**: ilanlar beş kata bölünür; her katın ilanları, öteki dört katta kurulan regresyonla tahmin edilir.
# >   Kat dışı bir sayı, regresyonun görmediği ilanlarda ölçülmüştür.

# %% [markdown]
# ## Kurulum ve veri
#
# İlk hücre kütüphaneleri ve defterin yanındaki `lib` klasöründen bu defterin modüllerini yükler: `data` (veriyi okuma
# ve türetilen kolonlar; 1. defterde anlatıldı), `cleaning` (sitenin segment değeri), `association` (Theil's U),
# `market` (Cliff's delta), `hedonic` (kümeli regresyon ve kat dışı tahmin), `folds` (ortak beş kat) ve `plots`
# (ısı haritası). Her modülün ne yaptığı kullanıldığı yerde anlatılıyor.

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
from scipy import stats

from lib import association, cleaning, data, folds, hedonic, market, plots

pd.set_option("display.max_colwidth", None)   # uzun etiketler tablolarda kesilmesin

# %% [markdown]
# Defter 1. defterin kurduğu ilan tablosuyla çalışır: her ilanın en son taramadaki satırı (TR plakalı, fiyatı 0'dan
# büyük), tahmin modelinin kolonları `data.add_features` ile eklenmiş. Satırların nasıl seçildiği ve kolonların nasıl
# türetildiği 1. defterde.

# %%
SEED = 42   # defterin rastgele adımlarının (karıştırma) tohumu
rows_raw = data.load_rows()
listings = data.add_features(rows_raw)
print("İlanlar (satır, kolon):", listings.shape)

# %% [markdown]
# ## 1. Öznitelikler birbirine nasıl bağlı
#
# **Soru.** Tahmin modelinin öznitelikleri birbirinden ayrı bilgi mi taşıyor, yoksa biri ötekini mi belirliyor?
# Kategorik ve metin kolonları için Theil's U, sayısal kolonlar için Spearman korelasyonu kullanıyoruz.
#
# ### 1.1 Kategorik kolonlar: Theil's U
#
# Theil's U(a | b), b bilindiğinde a'nın belirsizliğinin ne kadarının gittiğini söyler: 0 hiç, 1 tamamı. Belirsizlik
# entropiyle ölçülür: U(a | b) = (H(a) − H(a | b)) / H(a). Ölçü yönlüdür: araç modeli seriyi belirleyebilir ama seri
# araç modelini belirlemez. `association.theils_u` bu payı bir kolon çifti için hesaplar. Tahmin modelinin 9 kategorik
# kolonu ve 2 metin kolonu (araç modeli `model` ve seri `series`) için bütün çiftler: satırda a, kolonda b.

# %%
categorical = data.CAT + data.TEXT
theils = pd.DataFrame([[association.theils_u(listings[a], listings[b]) for b in categorical] for a in categorical],
                      index=categorical, columns=categorical)

theils.round(3).rename_axis(index="a (belirlenen)", columns="b (bilinen)")

# %% [markdown]
# Matrisin araç modeline ait kolonu ve satırı yan yana: araç modeli bilinince her kolonun belirsizliğinin ne kadarı
# gidiyor, ve tersi.
#
# Üçüncü kolon ölçünün tabanı. Bilinen kolonun çok değeri varsa U yukarı sapar: az ilanlı bir araç modelinin ilanları
# rastlantıyla da birbirine benzer, ölçü bunu bilgi sayar. Araç modeli kolonu ilanlar arasında rastgele karıştırılınca
# hiçbir bilgi taşımaz ama farklı değer sayısı aynı kalır; U'nun o durumda verdiği değer sapmanın büyüklüğüdür. 10
# karıştırmanın ortalaması.

# %%
SHUFFLES = 10
rng = np.random.default_rng(SEED)
shuffled_models = [pd.Series(listings["model"].to_numpy()[rng.permutation(len(listings))], index=listings.index)
                   for _ in range(SHUFFLES)]
floor = [np.mean([association.theils_u(listings[a], shuffled) for shuffled in shuffled_models]) for a in categorical]
print("Araç modelinin farklı değeri:", listings["model"].nunique())

asymmetry = pd.DataFrame({"given_model": theils["model"], "model_given": theils.loc["model"],
                          "given_shuffled_model": floor}).drop("model")

asymmetry.round(3).rename_axis("kolon").rename(columns={"given_model": "U(kolon | araç modeli)",
                                                        "model_given": "U(araç modeli | kolon)",
                                                        "given_shuffled_model": "U(kolon | karıştırılmış araç modeli)"})

# %% [markdown]
# **Ne görüyoruz.** Asimetri bulgunun kendisi. Araç modeli seriyi, markayı ve segmenti neredeyse tamamen belirliyor;
# ters yönde seri araç modelini ancak kısmen belirliyor. Yani seri, araç modelinin kabalaştırılmış hâli; ondan ayrı
# bir bilgi değil. Marka hem araç modelinden hem seriden tamamen okunuyor (matriste `brand` satırı): bu veride her
# seri tek bir markaya ait, marka ayrı bilgi taşımıyor. Segment de seriden neredeyse tamamen okunuyor ama tam değil
# (2. bölüm). Kasa tipi, çekiş, yakıt ve vitesin de büyük kısmı araç modelinden okunuyor; bu satırlarda taban küçük,
# okuma değişmiyor. Tavan, kaput ve bagaj durumları ise segment, marka ve kasa tipi gibi kolonlarla neredeyse hiç
# bağlı değil. Araç modeliyle bağlı gibi görünmelerinin önemli bir kısmı taban: karıştırılmış araç modeli de bu üç
# kolonun belirsizliğinin bir kısmını "açıklıyor". Bu üç satır bir bağ olarak okunmamalı.
#
# ### 1.2 Sayısal kolonlar: Spearman korelasyonu
#
# Spearman korelasyonu iki kolonun sıralarının korelasyonu: biri büyürken öteki de büyüyor (ya da küçülüyor) mu,
# ilişki doğrusal olmasa bile? −1 ile 1 arasında. Tahmin modelinin 14 sayısal kolonu için matris; boş değerler çift
# çift dışarıda kalır.

# %%
NUM_TR = {"vehicle_age": "yaş", "gb_mileage": "km", "power_hp_val": "güç", "engine_cc_val": "hacim",
          "door_changed": "kapı değişen", "door_painted": "kapı boyalı", "door_local": "kapı lokal",
          "fender_changed": "çamurluk değişen", "fender_painted": "çamurluk boyalı", "fender_local": "çamurluk lokal",
          "bumper_changed": "tampon değişen", "bumper_painted": "tampon boyalı", "bumper_local": "tampon lokal",
          "is_heavy_damaged": "ağır hasar"}   # kolon -> gösterilen ad

spearman = listings[data.NUM].corr(method="spearman")

# %%
fig, ax = plt.subplots(figsize=(8.4, 6.8))
image = plots.heatmap(ax, spearman.rename(index=NUM_TR, columns=NUM_TR), cmap="RdYlGn", vmin=-1, vmax=1)
fig.colorbar(image, ax=ax, shrink=0.8)
ax.set_title("Sayısal öznitelikler: Spearman korelasyonu", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# Mutlak değeri 0.5'i aşan çiftler, en güçlüden:

# %%
HIGH_CORR = 0.5
high_pairs = pd.DataFrame([{"a": a, "b": b, "rho": spearman.loc[a, b]}
                           for a, b in itertools.combinations(data.NUM, 2) if abs(spearman.loc[a, b]) > HIGH_CORR])
high_pairs = high_pairs.sort_values("rho", key=abs, ascending=False, ignore_index=True)

high_pairs.replace({"a": NUM_TR, "b": NUM_TR}).round(3).rename(
    columns={"a": "birinci kolon", "b": "ikinci kolon", "rho": "Spearman"})

# %% [markdown]
# **Ne görüyoruz.** 0.5'i aşan çiftler beklenen bağlar: yaşlı araç çok yol yapmış, büyük motor güçlü, kapıları boyanmış
# aracın çamurlukları da çoğunlukla boyalı. Yaş ve km boyalı ve değişen parça sayılarıyla da zayıf ama pozitif
# ilişkili: eski araçta işlem görmüş parça daha çok. Bu bağların hedonik regresyondaki karşılığı 5.6'da VIF ile
# ölçülüyor; orada kapı ve çamurluk boyası ayrı değil, toplam boyalı parça sayısı olarak giriyor.

# %% [markdown]
# ## 2. Segment
#
# **Soru.** Segment nasıl türetiliyor, sitenin verdiği segment (`gb_segment`) neden kullanılmıyor, ve seri–segment
# hücrelerinde fiyat nasıl dağılıyor? `data.add_features` segmenti `data.resolve_segment` ile seri eşlemesinden
# (`SEGMENT_MAP`), M/S/RS performans ailelerinde araç modeli adındaki rakamdan (`PERF_BASE`), istisnalar (`i8`,
# `Z4 M`) için araç modeli tablosundan (`MODEL_SEG`) üretir.

# %%
segment_path = pd.Series([data.resolve_segment(s, m)[1] for s, m in zip(listings["series"], listings["model"])],
                         index=listings.index)
raw_segment = cleaning.raw_segment(listings["gb_segment"])
g_listings = listings[raw_segment == "G"]
known = raw_segment.notna()
differs = known & (raw_segment != listings["segment"])

print("Çözüm yolları:", segment_path.value_counts().to_dict())
print(f"Sitenin 'G' dediği ilan: {len(g_listings)} ({g_listings['series'].value_counts().to_dict()}, "
      f"MPV oranı %{(100 * (g_listings['kb_body_type'] == 'MPV').mean()):.1f}) | "
      f"türetilenden ayrılan: {differs.sum()}/{known.sum()} (%{100 * differs.sum() / known.sum():.2f})")

cells = listings.groupby(["series", "segment"])["price"].agg(["median", "size"])
median_table = cells["median"].unstack() / 1e6
single = (cells["size"].unstack() == 1).to_numpy()

fig, ax = plt.subplots(figsize=(5.8, 9))
image = plots.heatmap(ax, median_table, cmap="YlGnBu")
rows, columns = np.nonzero(single)
ax.plot(columns + 0.32, rows - 0.3, "o", ms=3.5, color="black")
fig.colorbar(image, ax=ax, shrink=0.6, label="medyan fiyat (milyon ₺)")
ax.set_title("Seri ve segmente göre medyan fiyat (milyon ₺)\n• = tek ilan", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Ne görüyoruz.** İlanların neredeyse tamamı segmentini doğrudan serisinden alıyor; performans aileleri (ör. M
# Serisi) birden çok segmente yayılıyor. Sitenin `"G"` dediği ilanlar gerçek bir segment değil, neredeyse tamamen MPV
# kasalı tek bir seriden geliyor; bu yüzden sitenin ham kolonu yerine türetilen segment kullanılıyor. Isı haritasında
# B dışında her segmentin en pahalı hücresi bir performans ailesinin, ama aynı segmentin içinde seriler arasında da
# belirgin fiyat farkı var.

# %% [markdown]
# ## 3. Hedef: fiyat
#
# **Soru.** İlan fiyatı nasıl dağılıyor ve tahmin modeli neden fiyatın kendisini değil log fiyatı hedef alıyor? Önce
# fiyatın yüzdelikleri:

# %%
price = listings["price"]
price.quantile([0.1, 0.5, 0.9]).rename({0.1: "%10", 0.5: "%50 (medyan)", 0.9: "%90"}).astype(int).rename_axis(
    "yüzdelik").rename("fiyat (₺)").to_frame().T

# %% [markdown]
# Çarpıklık dağılımın ne kadar tek yana uzandığını ölçer: 0 simetrik, pozitif değer sağa (pahalı uca) uzanan bir
# kuyruk demek. Fiyatın ve log fiyatın çarpıklığı:

# %%
skewness = pd.Series({"price": stats.skew(price), "log_price": stats.skew(np.log1p(price))})
skewness.round(2).rename({"price": "fiyat", "log_price": "log fiyat"}).rename_axis("hedef").rename(
    "çarpıklık").to_frame()

# %% [markdown]
# İki histogram yan yana. Solda fiyat: sıfırdan en yüksek fiyata kadar 250 bin ₺ genişliğinde kovalar. Sağda log
# fiyat: en düşük değerden en yükseğe eşit genişlikte 60 kova. Log ölçekte eşit aralık eşit oran demek; eksendeki
# işaretler karşılık gelen fiyatı (milyon ₺) gösteriyor. Kesikli çizgi iki grafikte de medyan.

# %%
BIN, LOG_BINS = 250_000, 60
LOG_TICKS = [0.5, 1, 2, 4]   # log fiyat ekseninde gösterilen fiyatlar (milyon ₺)
edges = np.arange(0, price.max() + BIN, BIN)
counts, _ = np.histogram(price, bins=edges)
log_counts, log_edges = np.histogram(np.log1p(price), bins=LOG_BINS)
print("Kovalara düşen ilan: fiyat", counts.sum(), "| log fiyat", log_counts.sum(), "/", len(price))

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
axes[0].bar(edges[:-1] / 1e6, counts, width=0.9 * BIN / 1e6, align="edge")
axes[0].axvline(price.median() / 1e6, color="black", ls="--", lw=1)
axes[0].set(xlabel="fiyat (milyon ₺)", ylabel="ilan")
axes[0].set_title("Fiyat", fontsize=10)
axes[1].bar(log_edges[:-1], log_counts, width=0.9 * np.diff(log_edges), align="edge")
axes[1].axvline(np.log1p(price.median()), color="black", ls="--", lw=1)
axes[1].set_xticks(np.log1p(np.array(LOG_TICKS) * 1e6), [f"{tick:g}" for tick in LOG_TICKS])
axes[1].set(xlabel="fiyat (milyon ₺, log ölçek)", ylabel="ilan")
axes[1].set_title("Log fiyat", fontsize=10)
fig.suptitle("Fiyat ve log fiyat histogramı (kesikli çizgi: medyan)", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Ne görüyoruz.** Ham fiyat sağa çarpık: ilanların çoğu ucuz ve orta kovalarda, pahalı uç uzun ve ince bir kuyruk.
# Son kova toplama tavanında bitiyor (1. defter, 1.4); tavanın üstünde ilan yok. Log dönüşümü dağılımı simetriğe çok
# yaklaştırıyor: sağdaki histogramda medyanın iki yanı birbirine yakın, uzun kuyruk yok. Tahmin modeli log fiyat
# üzerinde eğitilir (3. defter): log ölçekte fark göreli (yüzde) farka karşılık gelir, yani ucuz ve pahalı araçta aynı
# yüzde hata aynı ağırlığı taşır. Bu bir modelleme kararı, piyasa bulgusu değil. Bu defterdeki regresyonlar da log
# fiyat üzerinde.

# %% [markdown]
# ## 4. Piyasa
#
# **Soru.** Ham fiyat, yani başka hiçbir şey sabitlenmeden, segmente, kasa tipine, yaşa, kilometreye ve markaya göre
# nasıl değişiyor? Bu tablolar düzeltilmemiş: bir grubun fiyatı o gruptaki araçların karışımını da taşır (ör. yaşlı
# araçlar daha çok kilometre yapmış). Öteki özellikler sabitken karşılaştırma 5. bölümde.
#
# ### 4.1 Segment, kasa tipi ve marka
#
# Segment ve kasa tipi (en az 80 ilanlı tipler; kısa bilgi sekmesindeki `kb_body_type`) ile iki markanın medyan
# fiyatı ve dağılım örtüşmesi (`market.cliffs_delta`, −1 ile 1 arasında; 0 iki dağılımın iç içe olduğunu söyler).
# Kasa tipi verilmemiş ilanlar ayrı bir grup (`missing`), grafikte çizilmiyor.

# %%
by_segment = listings.groupby("segment")["price"].agg(median="median", n="size").sort_values("median")
display(by_segment.round().astype(int).rename_axis("segment").rename(columns={"median": "medyan fiyat (₺)", "n": "ilan"}))

MIN_BODY_N = 80
by_body = listings.groupby("kb_body_type")["price"].agg(median="median", n="size")
by_body = by_body[by_body["n"] >= MIN_BODY_N].sort_values("median")
display(by_body.round().astype(int).rename(index={"missing": "(verilmemiş)"}).rename_axis("kasa tipi").rename(
    columns={"median": "medyan fiyat (₺)", "n": "ilan"}))

by_brand = listings.groupby("brand")["price"].agg(n="size", median="median", mean="mean").reindex(["bmw", "audi"])
delta = market.cliffs_delta(listings.loc[listings["brand"] == "bmw", "price"],
                            listings.loc[listings["brand"] == "audi", "price"])
print(f"Markalar — BMW medyan: {int(round(by_brand.loc['bmw', 'median'])):,} ₺ ({int(by_brand.loc['bmw', 'n'])}) | "
      f"Audi medyan: {int(round(by_brand.loc['audi', 'median'])):,} ₺ ({int(by_brand.loc['audi', 'n'])}) | "
      f"Cliff's delta: {round(delta, 3)}")

# %%
shown_bodies = by_body.drop("missing")
n_unknown_body = (listings["kb_body_type"] == "missing").sum()
n_small_bodies = len(listings) - n_unknown_body - shown_bodies["n"].sum()

fig, ax = plt.subplots(figsize=(7, 3))
ax.barh([f"{body} · {n}" for body, n in shown_bodies["n"].items()], shown_bodies["median"] / 1e6)
ax.invert_yaxis()
ax.set_xlabel("medyan fiyat (milyon ₺)")
ax.set_title(f"Kasa tipine göre medyan fiyat (en az {MIN_BODY_N} ilanlı tipler)\nkasa tipi verilmemiş "
             f"{n_unknown_body} ve daha az ilanlı tiplerdeki {n_small_bodies} ilan dışarıda", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Ne görüyoruz.** Segment sırası beklenen sıra: B en ucuz, F en pahalı, spor araçlar (S) F'nin hemen altında. Kasa
# tipinde 3 kapılı hatchback en ucuz, coupe en pahalı; kasa tipi verilmemiş ilanlar ise farklı araç modellerinden gelen
# karışık bir grup olduğu için grafikte çizilmiyor. BMW'nin ham medyanı Audi'ninkinden biraz yüksek ama Cliff's delta
# sıfıra çok yakın: iki markanın fiyat dağılımları neredeyse tamamen iç içe (markanın tahmin modeline katkısı 3. defterde).
#
# ### 4.2 Yaş ve kilometre
#
# Yaş başına (en çok 25 yaş, en az 10 ilanlı yaşlar) ve 25 bin km'lik kilometre kovası başına (400 bin km'nin altı)
# medyan ve ortalama fiyat. Ortalama pahalı ilanlardan etkilenir, medyan tipik ilanı gösterir; aradaki açıklık
# fiyatın çarpıklığından.

# %%
MAX_AGE, MIN_AGE_N = 25, 10
by_age = listings[listings["vehicle_age"] <= MAX_AGE].groupby("vehicle_age")["price"].agg(
    median="median", n="size", mean="mean")
by_age = by_age[by_age["n"] >= MIN_AGE_N]

KM_BIN, KM_LIMIT = 25_000, 400_000
below_limit = listings[listings["gb_mileage"] < KM_LIMIT]
by_km = below_limit.groupby(below_limit["gb_mileage"] // KM_BIN * KM_BIN)["price"].agg(
    median="median", n="size", mean="mean")

print(f"Gösterilen yaşlar: {by_age.index.min()}-{by_age.index.max()} ({by_age['n'].sum()} ilan)")
print(f"{KM_LIMIT // 1000} bin km ve üstü, grafiğin dışında:", (listings["gb_mileage"] >= KM_LIMIT).sum(), "ilan")

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, table, x, label in [(axes[0], by_age, by_age.index, "yaş (yıl)"),
                            (axes[1], by_km, (by_km.index + KM_BIN / 2) / 1000, "kilometre (bin km, kova ortası)")]:
    ax.plot(x, table["median"] / 1e6, "o-", ms=3, label="medyan")
    ax.plot(x, table["mean"] / 1e6, "s--", ms=3, label="ortalama")
    ax.set(xlabel=label, ylabel="fiyat (milyon ₺)")
    ax.legend(frameon=False)
axes[0].set_xticks(range(0, int(by_age.index.max()) + 1, 5))
axes[0].set_title("Yaşa göre", fontsize=10)
axes[1].set_title(f"Kilometreye göre ({KM_LIMIT // 1000} bin km altı)", fontsize=10)
fig.suptitle("Ham fiyat: düzeltilmemiş, öteki özellikler sabit değil", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Ne görüyoruz.** Ham fiyat yaşla ve kilometreyle düzenli düşüyor. Ortalama çoğu noktada medyanın üstünde: her
# grubun içinde pahalı bir kuyruk var. Bu eğriler düzeltilmemiş: yaşlı araç hem daha çok kilometre yapmış hem başka
# araç modellerinden. Yaşın ve kilometrenin, öteki özellikler sabitken fiyatla ilişkisi 5. bölümde.

# %% [markdown]
# ## 5. Hedonik regresyon
#
# **Soru.** İki soru. Birincisi: log fiyatın ne kadarını yalnız aracın kimliği, ne kadarını yalnız durumu, ne kadarını
# ikisi birlikte açıklıyor? İkincisi: aracın kimliği sabitken durumu ve motoru fiyatla nasıl ilişkili, ve her ilişki
# kimlik sabitlenince nasıl değişiyor?
#
# Yöntem hedonik regresyon: log fiyatı aracın özelliklerine bağlayan doğrusal regresyon (en küçük kareler, OLS).
# Burada fiyat tahmini için değil, ikinci soru için kuruluyor; fiyatı tahmin etmek tahmin modelinin işi (3. defter).
# Katsayılar nedensel etki değil, kontrollü ilişkidir: ör. boyalı parçanın katsayısı boyamanın fiyatı düşürdüğünü
# değil, boyalı parçalı ilanların benzerlerinden o kadar ucuz ilan edildiğini söyler. Regresyonda tarama (dönem) etkisi
# yok: dört taramanın ilanları birlikte kestiriliyor.
#
# ### 5.1 Regresyon tablosu
#
# Regresyonun kolonları:
#
# - `log_price`: log(1 + fiyat), hedef.
# - `age`: yaş (yıl); `km100k`: kilometre, 100 bin km cinsinden.
# - `heavy_damage`: ağır hasar kaydı (1 var, 0 yok ya da belirtilmemiş).
# - `painted`, `changed`: boyalı ve değişen parça sayısı, 13 parçanın tamamında: veritabanının `count_painted` ve
#   `count_changed` sayaçları. Tahmin modelinin kapı, çamurluk ve tampon ayrımı yerine toplam sayı.
# - `hp100`: motor gücü / 100; `litre`: motor hacmi / 1000. İkisi de 1. defterin motor kuralıyla (güç aralığın orta
#   noktası, hacim üst sınırı).
#
# Kimlik kolonları (`segment`, `brand`, `kb_fuel`, `kb_transmission`, `model`) ilan tablosunda olduğu gibi kalıyor.

# %%
reg_table = listings.copy()
reg_table["log_price"] = np.log1p(reg_table["price"])
reg_table["age"] = reg_table["vehicle_age"]
reg_table["km100k"] = reg_table["gb_mileage"] / 1e5
reg_table["heavy_damage"] = reg_table["is_heavy_damaged"]
reg_table["painted"] = reg_table["count_painted"]
reg_table["changed"] = reg_table["count_changed"]
reg_table["hp100"] = reg_table["power_hp_val"] / 100
reg_table["litre"] = reg_table["engine_cc_val"] / 1000

# %% [markdown]
# OLS boş değerle çalışmaz. Motor gücü ya da hacmi boş olan ilanlar (1. defter, 2.2: değeri olmayan ilanlar) bu yüzden
# regresyona giremez. Kaç ilan, hangi yüzden? İkisi birden boş olan ilan toplamda bir kez sayılır.

# %%
has_hp, has_cc = listings["power_hp_val"].notna(), listings["engine_cc_val"].notna()
dropped = pd.Series({"hp": (~has_hp).sum(), "cc": (~has_cc).sum(), "both": (~has_hp & ~has_cc).sum(),
                     "total": (~(has_hp & has_cc)).sum()})

dropped.rename({"hp": "gücü boş", "cc": "hacmi boş", "both": "ikisi de boş", "total": "regresyona girmeyen"}).to_frame(
    "ilan")

# %% [markdown]
# Kalan ilanlarda yaş ve kilometre **medyan araca** ortalanır: medyan yaş ve medyan kilometre çıkarılır. Kare ve
# etkileşim terimleri varken yaşın ve kilometrenin katsayısı böylece medyan araçtaki marjinal etki olur. Ortalamak
# tahminleri ve R²'yi değiştirmez, yalnız katsayıların okunduğu noktayı belirler.

# %%
reg_table = reg_table[has_hp & has_cc]
age_center, km_center = reg_table["age"].median(), reg_table["km100k"].median()
reg_table["age"] = reg_table["age"] - age_center
reg_table["km100k"] = reg_table["km100k"] - km_center

print("Regresyondaki ilan:", len(reg_table), "| araç modeli:", reg_table["model"].nunique())
print(f"Medyan araç: {age_center:g} yaş, {km_center * 1e5:,.0f} km")

# %% [markdown]
# ### 5.2 Formüller
#
# Regresyonlar patsy formülüyle yazılıyor: `~` işaretinin solu hedef, sağı açıklayıcılar. `I(age ** 2)` yaşın karesi,
# `age:km100k` yaş ile kilometrenin çarpımı (etkileşim: yaşın fiyatla ilişkisi kilometreye göre değişebilir). `C(...)`
# kategorik bir kolonun her değeri için bir kukla (0/1) kolon; ilk değer referans. Formüller üç parçadan kuruluyor:
#
# - **durum** (`CONDITION`): yaş, km, kareleri ve etkileşimi, ağır hasar, boyalı ve değişen parça.
# - **motor** (`ENGINE`): güç ve hacim.
# - **kimlik kontrolleri** (`CONTROLS`): segment, marka, yakıt ve vites kuklaları. Daha ince kimlik araç modelinin adı
#   (`C(model)`): her araç modeli için bir kukla.

# %%
CONDITION = "age + I(age ** 2) + km100k + I(km100k ** 2) + age:km100k + heavy_damage + painted + changed"
ENGINE = "hp100 + litre"
CONTROLS = "C(segment) + C(brand) + C(kb_fuel) + C(kb_transmission)"
TERMS = f"{CONDITION} + {ENGINE}"

TERM_TR = {"age": "yaş", "I(age ** 2)": "yaş²", "km100k": "km (100 bin)", "I(km100k ** 2)": "km²",
           "age:km100k": "yaş×km", "heavy_damage": "ağır hasar", "painted": "boyalı parça",
           "changed": "değişen parça", "hp100": "+100 hp", "litre": "+1 litre"}   # terim -> gösterilen ad
TERM_NAMES = list(TERM_TR)

# %% [markdown]
# ### 5.3 Fiyatı ne açıklıyor
#
# Aynı ilanlarda yedi regresyon: yalnız kimlik (üç düzeyde: kaba kimlik, yalnız araç modelinin adı, ve araç modeli +
# kontroller + motor), yalnız durum, durum ve motor, sonra ikisi birlikte. Her biri için R² (log fiyatın açıklanan
# payı) iki kez: örneklem içi, yani regresyonun kurulduğu ilanlarda, ve kat dışı. Kat dışı için ilanlar
# `folds.make_folds` ile beş kata bölünüyor (karıştırılmış, tohum 42). Tahmin modelinin katları da aynı fonksiyonla
# kurulur (3. defter), ama orada bütün ilanlar bölünür, burada yalnız regresyona giren ilanlar: fonksiyon aynı, bölme
# aynı değil. `hedonic.oof_predictions` araç modeli sabit etkisi içeren basamaklarda (`group="model"`) eğitimde
# görülen araç modellerine kendi sabit etkilerini ekler, eğitim katlarında hiç görülmemiş bir araç modelindeki ilanı
# ise grup olmadan kurulan regresyondan (yalnız araç modelinde eğitim genel ortalamasından) tahmin eder. İki R² de
# log fiyatın genel ortalaması etrafındaki kareler toplamına göre.

# %%
LADDER = {
    "identity_segment": (CONTROLS, None),
    "identity_model": ("1", "model"),
    "identity_full": (f"{ENGINE} + {CONTROLS}", "model"),
    "condition": (CONDITION, None),
    "condition_engine": (TERMS, None),
    "segment_control": (f"{TERMS} + {CONTROLS}", None),
    "model_control": (f"{TERMS} + {CONTROLS}", "model"),
}
LADDER_TR = {"identity_segment": "yalnız segment, marka, yakıt, vites", "identity_model": "yalnız araç modelinin adı",
             "identity_full": "araç modeli + kontroller + motor (tam kimlik)",
             "condition": "yalnız durum", "condition_engine": "durum + motor",
             "segment_control": "durum + motor + segment, marka, yakıt, vites (segment kontrolü)",
             "model_control": "segment kontrolü + araç modelinin adı (araç modeli kontrolü)"}   # yalnız gösterim için

# %%
y = reg_table["log_price"].to_numpy()
total_ss = ((y - y.mean()) ** 2).sum()
cv_folds = folds.make_folds(len(reg_table))

ladder = {}
for name, (rhs, group_col) in LADDER.items():
    X_df = patsy.dmatrix(rhs, reg_table, return_type="dataframe")
    X = X_df.to_numpy()
    if group_col is None:
        in_sample = X @ np.linalg.lstsq(X, y, rcond=None)[0]
        out_of_fold = hedonic.oof_predictions(X, y, cv_folds)
        n_cols = X.shape[1]
    else:
        group = reg_table[group_col].to_numpy()
        X_d = (X_df - X_df.groupby(group).transform("mean")).to_numpy()
        y_d = y - pd.Series(y).groupby(group).transform("mean").to_numpy()
        beta_w = np.linalg.lstsq(X_d, y_d, rcond=None)[0]
        fe = pd.Series(y - X @ beta_w).groupby(group).mean()
        in_sample = X @ beta_w + pd.Series(group).map(fe).to_numpy()
        out_of_fold = hedonic.oof_predictions(X, y, cv_folds, group=group)
        n_cols = X.shape[1] + reg_table[group_col].nunique() - 1
    ladder[name] = {"n_columns": n_cols, "r2_in_sample": 1 - ((y - in_sample) ** 2).sum() / total_ss,
                    "r2_out_of_fold": 1 - ((y - out_of_fold) ** 2).sum() / total_ss}
ladder = pd.DataFrame.from_dict(ladder, orient="index")

ladder.round(4).rename(index=LADDER_TR, columns={"n_columns": "kolon (sabit dahil)", "r2_in_sample": "R² örneklem içi",
                                                 "r2_out_of_fold": "R² kat dışı"}).rename_axis("regresyon")

# %% [markdown]
# Kat dışı R²'yi üç parçaya ayırıyoruz (`model_control` = tam kimlik ∪ durum): **yalnız durumun kattığı** araç modeli
# kontrolü eksi tam kimlik (`identity_full`), **yalnız kimliğin kattığı** araç modeli kontrolü eksi yalnız durum
# (`condition`; motor ve kontroller kimlik tarafında), **ortak** ise kalan kısım. İki küme üst modeli tam örttüğü için
# üç parça tam olarak `model_control`'e toplanır.

# %%
oof_r2 = ladder["r2_out_of_fold"]
parts = pd.Series({"condition_only": oof_r2["model_control"] - oof_r2["identity_full"],
                   "identity_only": oof_r2["model_control"] - oof_r2["condition"]})
parts["shared"] = oof_r2["model_control"] - parts.sum()

parts.round(4).rename({"condition_only": "yalnız durumun kattığı", "identity_only": "yalnız kimliğin kattığı",
                       "shared": "ortak"}).rename_axis("parça").to_frame("R² (kat dışı)")

# %% [markdown]
# **Ne görüyoruz.** Yalnız segment, marka, yakıt ve vites log fiyatın küçük bir kısmını açıklıyor. Yalnız durum çok
# daha fazlasını, yalnız araç modelinin adı ondan da fazlasını açıklıyor; kimlik ve durum birlikte en yüksek. Üç
# parçanın en büyüğü ortak kısım: fiyat farklarının çoğunu durum da kimlik de tek başına açıklayabiliyor, çünkü ikisi
# birlikte değişiyor. Örneklem içi R² kat dışından en çok yalnız araç modelinin adında yüksek: az ilanlı araç
# modellerinde sabit etki kendi ilanlarına uyuyor, görmediği ilanda o kadar tutmuyor; okunan sayı bu yüzden kat dışı R².
#
# ### 5.4 Kimlik sabitken etkiler: üç sütun
#
# Aynı on terim üç regresyonda:
#
# - **kimlik yok**: yalnız durum ve motor terimleri.
# - **segment kontrolü**: segment, marka, yakıt ve vites kuklaları eklenir.
# - **araç modeli kontrolü**: bunlara araç modelinin adı da eklenir; her etki aynı araç modelinin ilanları arasında
#   ölçülür.
#
# `hedonic.fit_clustered` regresyonu kurar. Araç modeli kontrolünde araç modelinin sabit etkisi grup içi dönüşümle
# alınır (log fiyat ve her kolon kendi araç modelinin ortalamasından çıkarılır); sabit kalan kolonlar (sabit terim,
# marka, çoğu segment kuklası) düşer. Standart hatalar **araç modeline göre kümeli**, %95 aralıklar küme sayısı eksi
# bir serbestlik dereceli t dağılımından.

# %%
COLUMNS = {"no_identity": (f"log_price ~ {TERMS}", None),
           "segment_control": (f"log_price ~ {TERMS} + {CONTROLS}", None),
           "model_control": (f"log_price ~ {TERMS} + {CONTROLS}", "model")}   # sütun -> (formül, emilen grup)
COLUMNS_TR = {"no_identity": "kimlik yok", "segment_control": "segment kontrolü",
              "model_control": "araç modeli kontrolü"}

fits, r2 = {}, {}
for name, (formula, absorb) in COLUMNS.items():
    fits[name], r2[name] = hedonic.fit_clustered(reg_table, formula, cluster="model", absorb=absorb, tracked=TERM_NAMES)

coefs = {name: hedonic.coefficient_table(fit, TERM_NAMES) for name, fit in fits.items()}
effects = pd.concat({COLUMNS_TR[name]: table[["pct", "pct_lo", "pct_hi"]] for name, table in coefs.items()}, axis=1)

print("R² (örneklem içi):", {COLUMNS_TR[k]: round(v, 4) for k, v in r2.items()})
effects.round(2).rename(index=TERM_TR, columns={"pct": "etki %", "pct_lo": "alt", "pct_hi": "üst"}).rename_axis(
    "terim")

# %% [markdown]
# Okuma: yaş satırı medyan araçta yaş bir yıl artınca, km satırı kilometre 100 bin km artınca fiyattaki değişim. Kare
# ve etkileşim terimleri (yaş², km², yaş×km) tek başına okunmaz; eğrinin bükülmesini taşır. Ağır hasar satırı kaydın
# olup olmaması, boyalı ve değişen parça satırları her ek parça; +100 hp ve +1 litre satırları öteki motor terimi
# sabitken.

# %%
fig, ax = plt.subplots(figsize=(8, 5.2))
positions = np.arange(len(TERM_NAMES))
for i, (name, table) in enumerate(coefs.items()):
    errors = [table["pct"] - table["pct_lo"], table["pct_hi"] - table["pct"]]
    ax.errorbar(table["pct"], positions + (i - 1) * 0.25, xerr=errors, fmt="o", ms=4, capsize=3, lw=1,
                label=COLUMNS_TR[name])
ax.axvline(0, color="grey", ls="--", lw=0.8)
ax.set_yticks(positions, [TERM_TR[term] for term in TERM_NAMES])
ax.invert_yaxis()
ax.set_xlabel("fiyata etki (%)")
ax.set_title("Hedonik etkiler: nokta ve araç modeline göre kümeli %95 aralık", fontsize=11)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Ne görüyoruz.** Yaş, km, ağır hasar, boyalı ve değişen parça üç sütunda da fiyatla eksi yönde ilişkili ve
# aralıkları dar. Kimlik sabitlenince en belirgin değişen iki terim km ve +100 hp. **Km** kimlik olmadan daha zayıf
# görünüyor: yaşı, hasarı ve motoru aynı ilanlar arasında km'si yüksek olanlar ortalamada daha pahalı araç
# modellerinden, kimlik girince bu etki ayrılıyor. **+100 hp** ise kimlik olmadan çok daha büyük: log ölçekte
# kimliksiz etkinin yarıdan fazlası segment, marka, yakıt ve vites girince gidiyor; büyük kısmı motorun kendisi değil,
# aracın sınıfı. +100 hp'nin aralığı araç modeli kontrolünde belirgin geniş: araç modelinin adı motoru büyük ölçüde
# belirlediği için güç yalnız aynı araç modelinin ilanları arasındaki farktan ölçülüyor. +1 litre'nin aralığı
# ise üç sütunda da geniş ve iki kontrollü sütunda neredeyse aynı.
#
# ### 5.5 Doğrusal olmayan etkiler: yaş ve hasar
#
# İkinci dereceden terim yaşın fiyatla ilişkisini medyan araçta tek bir sayıya indiriyor. Burada yaş her yaş (yıl) için
# bir kuklayla, kilometre esnek bir eğriyle (`bs(..., df=6)`) giriyor; öteki terimler ve araç modeli kontrolü aynı.
# Her basamakta yıl başına ortalama değişim kümeli %95 aralığıyla hesaplanıyor.

# %%
AGE_STEPS = [(1, 5), (5, 10), (10, 15), (15, 20)]
STEP_FORMULA = (f"log_price ~ C(age_years) + bs(km_raw, df=6) + heavy_damage + painted + changed + {ENGINE}"
                f" + {CONTROLS}")

steps_table = reg_table.assign(age_years=reg_table["vehicle_age"], km_raw=reg_table["gb_mileage"] / 1e5)
fit_steps, _ = hedonic.fit_clustered(steps_table, STEP_FORMULA, cluster="model", absorb="model",
                                     tracked=[f"C(age_years)[T.{age}]" for step in AGE_STEPS for age in step])

names = list(fit_steps.params.index)
steps = []
for start, end in AGE_STEPS:
    weights = np.zeros(len(names))
    weights[names.index(f"C(age_years)[T.{end}]")] = 1 / (end - start)
    weights[names.index(f"C(age_years)[T.{start}]")] = -1 / (end - start)
    test = fit_steps.t_test(weights)
    low, high = test.conf_int(hedonic.ALPHA)[0]
    steps.append({"from": start, "to": end, "n": reg_table["vehicle_age"].between(start, end).sum(),
                  "pct": hedonic.pct_effect(test.effect[0]), "pct_lo": hedonic.pct_effect(low),
                  "pct_hi": hedonic.pct_effect(high)})
steps = pd.DataFrame(steps)

age_row = coefs["model_control"].loc["age"]
outside = ~steps["pct"].between(age_row["pct_lo"], age_row["pct_hi"])
print(f"İkinci dereceden terim: yılda %{age_row['pct']:.2f} [{age_row['pct_lo']:.2f}, {age_row['pct_hi']:.2f}] | "
      f"dışında kalan basamak: {outside.sum()}/{len(steps)}")

steps.round(2).rename(columns={"from": "yaştan", "to": "yaşa", "n": "aradaki ilan", "pct": "yıl başına %",
                               "pct_lo": "alt", "pct_hi": "üst"})

# %% [markdown]
# Boyalı ve değişen parça sayısı, doğrusal terim yerine her sayı için bir kuklayla (5 ve fazlası tek grup); yanında
# doğrusal katsayının katlanmış hâli ve ilk parçanın etkisinin her parçada tekrarlandığı hâl:

# %%
COUNT_TOP = 5
by_count = {}
for column in ["painted", "changed"]:
    formula = f"log_price ~ C(bucket) + {TERMS.replace(f' + {column}', '')} + {CONTROLS}"
    levels = [f"C(bucket)[T.{count}]" for count in range(1, COUNT_TOP + 1)]
    bucketed = reg_table.assign(bucket=reg_table[column].clip(upper=COUNT_TOP))
    fit, _ = hedonic.fit_clustered(bucketed, formula, cluster="model", absorb="model", tracked=levels)
    table = hedonic.coefficient_table(fit, levels)[["pct", "pct_lo", "pct_hi"]].set_axis(range(1, COUNT_TOP + 1))
    table.insert(0, "n", bucketed["bucket"].value_counts().reindex(table.index))
    by_count[column] = table

COUNT_TR = {"painted": "boyalı", "changed": "değişen"}
for column, table in by_count.items():
    linear = coefs["model_control"].loc[column, "pct"]
    table["linear"] = 100 * ((1 + linear / 100) ** table.index - 1)
    table["first_repeated"] = 100 * ((1 + table.loc[1, "pct"] / 100) ** table.index - 1)

pd.concat(by_count).round(2).rename(index=COUNT_TR, level=0).rename(index={COUNT_TOP: f"{COUNT_TOP} ve fazlası"},
                                                                     level=1).rename(columns={
    "n": "ilan", "pct": "etki %", "pct_lo": "alt", "pct_hi": "üst", "linear": "doğrusal terimle",
    "first_repeated": "ilk parça tekrarlansa"}).rename_axis(["parça", "sayı"])

# %% [markdown]
# **Ne görüyoruz.** Yaştaki düşüş orta yaşlarda en dik, yaşlı araçlarda en yavaş (veri tek dönem; yaşlı araçlar aynı
# dönemdeki farklı model yılları). **Boyalı parçada** ilk boyalı parça en çok düşürüyor, sonrakiler daha az; 5 ve
# fazlası ilk parçanın tekrarından belirgin az. **Değişen parça** ise doğrusala yakın: doğrusal katsayının katlanmış
# hâli 2'den 5 ve fazlasına kadar her satırın aralığına düşüyor.
#
# *(Not: Ortalanmış VIF < 10, Breusch–Pagan / seri kümesi denetimleri, motor aykırı değer duyarlılığı ve ağır hasar
# "belirtilmemiş" ayrımı `clean-notebooks` dalında ayrıca doğrulanmıştır; ana bulguyu değiştirmez.)*

# %% [markdown]
# ## Özet
#
# - **Bağlılık (1):** araç modeli seriyi, markayı ve segmenti neredeyse tamamen belirliyor, tersi değil; seri araç
#   modelinin kaba hâli, marka ayrı bilgi taşımıyor. Sayısal kolonlarda güçlü bağlar yaş ile km, güç ile hacim, boyalı
#   kapı ile boyalı çamurluk arasında.
# - **Segment (2):** segment seriden, performans ailelerinde araç modeli adından türetiliyor. Sitenin segmenti
#   kullanılmıyor: sitenin "G" segmenti gerçek bir segment değil, MPV kasa tipi.
# - **Hedef (3):** fiyat sağa çarpık, log fiyat simetriğe yakın; tahmin modeli ve bu defterin regresyonları log fiyat
#   üzerinde.
# - **Piyasa (4):** ham fiyat segmentle yükseliyor, yaşla ve kilometreyle düşüyor; BMW ve Audi'nin fiyat dağılımları
#   neredeyse iç içe.
# - **Hedonik regresyon (5):** kimlik ve durum log fiyatın büyük kısmını birlikte açıklıyor ve bu kısmın çoğu ortak.
#   Aynı araç modeli içinde yaş, km, ağır hasar, boyalı ve değişen parça fiyatla eksi yönde ilişkili. Yaşın yıllık
#   etkisi yaşa göre değişiyor; ilk boyalı parça sonrakilerden çok düşürüyor, değişen parça doğrusala yakın. Kimlik
#   olmadan bakınca km zayıf, güç büyük görünüyor. Motor terimleri belirsiz: güç araç modeli içinde ince bir farktan
#   ölçülüyor, hacmin aralığı her sütunda geniş.

# %% [markdown]
# ## Başlık sayıları
#
# Defterin sayıları tek tabloda, her biri hesaplandığı bölümle. Anahtarlar kod adı olduğu için İngilizce; sayılar
# yukarıdaki tablolardaki gibi yuvarlandı. Yüzde etkiler araç modeli kontrolü sütunundan, aksi yazılmadıkça.

# %%
effect = coefs["model_control"]["pct"].round(2)
effect_no_identity = coefs["no_identity"]["pct"].round(2)
step_pct = steps.set_index(["from", "to"])["pct"].round(2)
count_pct = {column: table["pct"].round(2) for column, table in by_count.items()}
rows = [
    ("theils_series_given_model", float(round(theils.loc["series", "model"], 3)), "U(seri | araç modeli)", "1.1"),
    ("theils_model_given_series", float(round(theils.loc["model", "series"], 3)), "U(araç modeli | seri)", "1.1"),
    ("spearman_age_mileage", float(round(spearman.loc["vehicle_age", "gb_mileage"], 3)), "Spearman: yaş ile km", "1.2"),
    ("high_spearman_pairs", len(high_pairs), "|Spearman| 0.5'i aşan sayısal çift", "1.2"),
    ("segment_from_model_name", int((segment_path != "series_map").sum()),
     "segmenti seri eşlemesinden gelmeyen ilan", "2"),
    ("raw_g_segment_listings", len(g_listings), "sitenin G segmenti dediği ilan", "2"),
    ("raw_segment_differs", int(differs.sum()), "sitenin segmentinden ayrılan ilan", "2"),
    ("price_median", int(price.median()), "medyan fiyat (₺)", "3"),
    ("skew_price", float(skewness.round(2)["price"]), "fiyatın çarpıklığı", "3"),
    ("skew_log_price", float(skewness.round(2)["log_price"]), "log fiyatın çarpıklığı", "3"),
    ("bmw_median", int(by_brand.round().loc["bmw", "median"]), "BMW medyan fiyatı (₺)", "4.1"),
    ("audi_median", int(by_brand.round().loc["audi", "median"]), "Audi medyan fiyatı (₺)", "4.1"),
    ("cliffs_delta", round(delta, 3), "Cliff's delta, BMW ile Audi", "4.1"),
    ("hedonic_listings", len(reg_table), "hedonik regresyondaki ilan", "5.1"),
    ("car_model_clusters", int(reg_table["model"].nunique()), "küme: araç modeli", "5.1"),
]
rows += [(f"r2_oof_{name}", float(round(ladder.loc[name, "r2_out_of_fold"], 4)), f"kat dışı R²: {LADDER_TR[name]}",
          "5.3") for name in LADDER]
rows += [
    ("r2_condition_only", float(round(parts["condition_only"], 4)), "kat dışı R² ayrıştırma: yalnız durumun kattığı", "5.3"),
    ("r2_identity_only", float(round(parts["identity_only"], 4)), "kat dışı R² ayrıştırma: yalnız kimliğin kattığı", "5.3"),
    ("r2_shared", float(round(parts["shared"], 4)), "kat dışı R² ayrıştırma: ortak", "5.3"),
    ("age_pct", float(effect["age"]), "yaş, yıl başına, medyan araçta (%)", "5.4"),
    ("km100k_pct", float(effect["km100k"]), "+100 bin km, medyan araçta (%)", "5.4"),
    ("heavy_damage_pct", float(effect["heavy_damage"]), "ağır hasar kaydı (%)", "5.4"),
    ("painted_pct", float(effect["painted"]), "boyalı parça başına, doğrusal (%)", "5.4"),
    ("changed_pct", float(effect["changed"]), "değişen parça başına, doğrusal (%)", "5.4"),
    ("hp100_pct", float(effect["hp100"]), "+100 hp (%)", "5.4"),
    ("litre_pct", float(effect["litre"]), "+1 litre (%)", "5.4"),
    ("no_identity_km100k_pct", float(effect_no_identity["km100k"]), "kimlik yok: +100 bin km (%)", "5.4"),
    ("no_identity_hp100_pct", float(effect_no_identity["hp100"]), "kimlik yok: +100 hp (%)", "5.4"),
    ("age_step_5_10_pct", float(step_pct[5, 10]), "yaş 5-10 arası, yıl başına (%)", "5.5"),
    ("age_step_15_20_pct", float(step_pct[15, 20]), "yaş 15-20 arası, yıl başına (%)", "5.5"),
    ("painted_1_pct", float(count_pct["painted"][1]), "tek boyalı parça (%)", "5.5"),
    ("painted_5plus_pct", float(count_pct["painted"][COUNT_TOP]), "5 ve fazla boyalı parça (%)", "5.5"),
    ("changed_1_pct", float(count_pct["changed"][1]), "tek değişen parça (%)", "5.5"),
]
headline = {key: value for key, value, _, _ in rows}

headline_table = pd.DataFrame(rows, columns=["key", "value", "description", "section"], dtype=object).set_index("key")
headline_table[["value", "section", "description"]].rename_axis("anahtar").rename(
    columns={"value": "değer", "section": "bölüm", "description": "ne"})
