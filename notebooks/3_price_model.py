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
# # 3. Tahmin modeli
#
# **Bu defter.** Tahmin modeli nasıl kuruldu ve ne kadar iyi? Önce tahmin modelinin girdisini, eğitimini ve görmediği
# ilanlardaki hatasını kuruyoruz. Sonra onu iki basit medyan kuralıyla ve başka bir algoritmayla (CatBoost) aynı
# katlarda karşılaştırıyoruz. Ardından tahmin modelinin neyi kullandığına bakıyoruz: marka bir şey katıyor mu ve bir
# öznitelik çıkınca hata ne kadar büyüyor (LOFO). Son bölüm servis edilen son tahmin modeline ayrılmış.
#
# | bölüm | soru |
# |---|---|
# | Kurulum ve veri | Hangi ilanlarla çalışıyoruz, ağır adımlar nasıl saklanıyor? |
# | 1. Tahmin modeli | Neye bakıyor, nasıl eğitiliyor, görmediği ilanlarda ne kadar yanılıyor? |
# | 2. Tabanlar ve karşılaştırma | Araç modeli + yıl medyanına ve CatBoost'a göre nerede? |
# | 3. Marka ablasyonu | Seri ve araç modeli bilinince marka bir şey katıyor mu? |
# | 4. Öznitelik katkısı: LOFO | Bir öznitelik çıkınca hata ne kadar büyüyor? |
# | 5. Son tahmin modeli | Servis edilen tahmin modeli nasıl eğitiliyor? |
# | Özet | Defterin gösterdikleri |
# | Başlık sayıları | Defterin sayıları, hesaplandıkları bölümle, tek tabloda |
#
# Defter veritabanını yalnız okur. Yazdığı tek yer kendi önbelleği (`data/cache/`, Kurulum ve veri). İlan numaraları
# (`ad_id`) hiçbir çıktıda gösterilmez; satıcıların yazdığı metinler bu defterde hiç okunmaz.
# Sonuçların sayıları metinde yazılmaz, hücre çıktılarında görünür; metin neye bakılacağını ve ne görüldüğünü söyler.

# %% [markdown]
# > **Terimler** (araç modeli, tahmin modeli, ilan, öznitelik ve model yılı 1. defterdeki, log fiyat ve kat dışı 2.
# > defterdeki anlamıyla)
# >
# > - **kat**: ilanlar beş kata bölünür. Bir katın ilanları, öteki dört katta eğitilen tahmin modeliyle tahmin edilir;
# >   bu **kat dışı** tahmindir. Bir katın **eğitim kısmı** öteki dört kat, **doğrulama kısmı** katın kendisi.
# > - **hata ölçüleri**, hepsi ₺ fiyat üzerinde (log tahmin exp(tahmin) − 1 ile ₺'ye çevrilir): **MAE** ortalama mutlak
# >   hata (₺); **MedAE** medyan mutlak hata (₺), tipik ilanın hatası; **RMSE** hata karelerinin ortalamasının kökü
# >   (₺), büyük hataları ağır tartar; **MAPE** gerçek fiyatın yüzdesi olarak ortalama mutlak hata; **R²** fiyatın
# >   ilanlar arasındaki değişiminin açıklanan payı.
# > - **taban**: tahmin modeliyle karşılaştırılan basit kural (2. bölüm).

# %% [markdown]
# ## Kurulum ve veri
#
# İlk hücre kütüphaneleri ve `lib` klasöründen bu defterin modüllerini yükler: `data` (veriyi okuma ve türetilen
# kolonlar; 1. defter), `folds` (ortak beş kat; 2. defter), `model` (kat matrisleri, LightGBM ve CatBoost koşumları,
# hata ölçüleri, medyan tabanı) ve `cache` (önbellek). Her modülün ne yaptığı kullanıldığı yerde anlatılıyor.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lib import cache, data, folds, model

pd.set_option("display.max_colwidth", None)   # uzun etiketler tablolarda kesilmesin

# %% [markdown]
# Defter 1. defterin ilan tablosuyla çalışır: her ilanın en son taramadaki satırı, tahmin modelinin kolonları
# `data.add_features` ile eklenmiş. Satırların nasıl seçildiği ve kolonların nasıl türetildiği 1. defterde.

# %%
listings = data.add_features(data.load_rows())
print("İlanlar (satır, kolon):", listings.shape)

# %% [markdown]
# **Önbellek.** Tahmin modelini beş katta eğitmek bu makinede onlarca saniye sürüyor ve defter bunu otuzdan fazla kez
# yapıyor. Bu ağır adımlar `cache.load_or_run(fonksiyon, argümanlar ...)` ile çağrılıyor: `data/cache/` altında aynı
# anahtarlı bir kayıt varsa okunur; yoksa fonksiyon koşar ve sonucu kaydedilir. Anahtar şunları kapsar:
#
# - veritabanı dosyasının (`data/cars.duckdb`) parmak izi (sha256);
# - fonksiyonun lib modülünün ve onun import ettiği lib modüllerinin metni (ayarlar bu modüllerde);
# - temel paketlerin sürümleri (numpy, pandas, scikit-learn, LightGBM, CatBoost ...);
# - fonksiyonun adı ve argümanlarının içeriği: tablonun her değeri, katlar, çıkarılan ya da eklenen kolonlar.
#
# Bunlardan biri değişince adım yeniden koşar; eski bir kayıt sessizce okunmaz. Kayıt yoksa defter baştan sona uzun
# sürer, kayıtlar varsa birkaç saniye. Veritabanının bu koşumdaki parmak izinin başı:

# %%
print("Veritabanı:", cache.db_digest()[:16])

# %% [markdown]
# ## 1. Tahmin modeli
#
# **Soru.** Tahmin modeli neye bakıyor, nasıl eğitiliyor ve görmediği ilanlarda ne kadar yanılıyor?
#
# ### 1.1 Girdi, hedef ve katlar
#
# Girdi 1. defterdeki öznitelikler (`data.FEATURES`): araç modeli ve seri adı (metin), dokuz kategorik ve on dört
# sayısal kolon. Hedef log fiyat, log(1 + fiyat) (2. defter, 3. bölüm). Katlar `folds.make_folds` ile kuruluyor:
# karıştırılmış beş kat, tohum 42; 2. defterin hedonik regresyonu da aynı fonksiyonu kullanıyor. Katlar satır sırasına
# bağlı; `data.load_rows` ilanları `ad_id` sırasıyla verdiği için her koşumda aynı katlar çıkar.

# %%
model_table = listings[data.FEATURES + ["price"]]
price = model_table["price"].to_numpy(dtype=float)
cv_folds = folds.make_folds(len(model_table))
print("Öznitelik:", len(data.FEATURES), "| ilan:", len(model_table))

pd.Series([len(valid) for _, valid in cv_folds], index=range(1, folds.N_FOLDS + 1)).rename_axis("kat").rename(
    "doğrulama kısmındaki ilan").to_frame().T

# %% [markdown]
# ### 1.2 Bir katın matrisi
#
# `model.fold_matrices` bir katın eğitim ve doğrulama matrisini kurar. Her adım yalnız eğitim kısmından öğrenilir,
# doğrulama kısmına yalnız uygulanır; böylece doğrulama ilanlarının hiçbir bilgisi eğitime sızmaz.
#
# - **Kategorik kolonlar** tamsayı kodlara çevrilir: değerler eğitim kısmında ilk görüldükleri sırayla 0, 1, 2 ...;
#   eğitim kısmında hiç görülmemiş bir değer −1 alır. LightGBM bu kolonları kategorik olarak işler.
# - **Sayısal kolonlar** olduğu gibi girer; boş değer boş kalır, LightGBM boşluğu kendisi işler.
# - **Araç modeli ve seri adı** sayılara çevrilir: önce karakter TF-IDF'i (kelime içindeki 3–5 harflik parçaların
#   ağırlıkları; en az 5 ilanda geçen parçalar), sonra SVD ile TF-IDF'in çok sayıdaki kolonundan araç modeli için 150,
#   seri için 20 kolona indirgeme. Araç modelinin yüzlerce değeri var ve çoğu az ilanlı; ad parçaları sayesinde az
#   ilanlı bir araç modeli, adı benzeyen araç modellerinden bilgi ödünç alabiliyor ("320i" ile "320d" gibi). TF-IDF ilan
#   açıklamasına değil, yalnız bu iki ada uygulanıyor; satıcının yazdığı metin tahmin modeline hiçbir biçimde girmez.

# %%
print("TF-IDF ayarı:", model.TFIDF)
print("SVD boyutu:", model.TEXT_SVD)

X_train, X_valid, categorical = model.fold_matrices(model_table, *cv_folds[0])
print("1. katın matrisleri (satır, kolon): eğitim", X_train.shape, "| doğrulama", X_valid.shape)

# %% [markdown]
# Matrisin kolonları türlerine göre; aynı sayım 5. bölümde son tahmin modelinin matrisi için de yapılıyor:

# %%
KIND_TR = {"categorical": "kategorik", "numeric": "sayısal", "model": "araç modeli adı (SVD)",
           "series": "seri adı (SVD)"}   # yalnız gösterim için


def column_kinds(columns, categorical):
    """Matris kolonlarının türü: kategorik, sayısal ya da hangi adın SVD kolonu. Döndürür: tür başına kolon sayısı."""
    kinds = ["categorical" if c in categorical else c.split("_")[0] if c.startswith(("model_", "series_"))
             else "numeric" for c in columns]
    return pd.Series(kinds).value_counts().reindex(list(KIND_TR))


column_kinds(X_train.columns, categorical).rename(KIND_TR).rename_axis("kolon türü").rename("kolon").to_frame()

# %% [markdown]
# ### 1.3 LightGBM ve ayarları
#
# Tahmin modeli LightGBM: art arda eklenen karar ağaçları, her yeni ağaç öncekilerin bıraktığı hatayı küçültür.
# Ayarlar `model` modülünde adlı sabitler (`model.LGB_PARAMS`, `model.EARLY_STOP`); iş parçacığı sayısı sonucu
# değiştirmiyor (`tests/lib/test_model.py`) ama son tahmin modelinin metnine yazıldığı için sabit.

# %%
print("LightGBM ayarları:", model.LGB_PARAMS)
print("Erken durdurma:", model.EARLY_STOP, "tur")

# %% [markdown]
# ### 1.4 Kat dışı koşum
#
# `model.oof_lightgbm` beş katın her birinde matrisleri kurar, LightGBM'i eğitim kısmında erken durdurmayla eğitir ve
# doğrulama kısmını tahmin eder. Döndürür: her ilanın kat dışı log tahmini ve her katta seçilen ağaç sayısı. Bütün
# öznitelikli bu koşum defterin **temel koşumu**; 3. ve 4. bölümdeki her koşum ona göre okunuyor. Önbellekten:

# %%
base = cache.load_or_run(model.oof_lightgbm, model_table, cv_folds)
base_price = np.expm1(base["pred_log"])
print("Erken durdurmanın seçtiği ağaç sayısı, kat kat:", base["trees"])

# %% [markdown]
# Beş hata ölçüsü. Aynı tablo aşağıda her karşılaştırmada kullanılıyor: ₺ ölçüleri tam sayıya, MAPE iki, R² dört haneye
# yuvarlanır.

# %%
METRIC_TR = {"mae": "MAE (₺)", "medae": "MedAE (₺)", "rmse": "RMSE (₺)", "mape": "MAPE (%)", "r2": "R²"}


def metric_table(predictions):
    """Her ₺ tahmini için beş hata ölçüsü (model.price_metrics), gösterildiği gibi yuvarlanmış; tahmin başına satır."""
    table = pd.DataFrame({name: model.price_metrics(price, pred) for name, pred in predictions.items()}).T
    rounded = table.round({"mae": 0, "medae": 0, "rmse": 0, "mape": 2, "r2": 4})
    return rounded.astype({"mae": int, "medae": int, "rmse": int})


base_metrics = model.price_metrics(price, base_price)
metric_table({"lightgbm": base_price}).rename(index={"lightgbm": "tahmin modeli (LightGBM)"}, columns=METRIC_TR)

# %% [markdown]
# **Ne görüyoruz.** Tipik ilanın hatası (MedAE) ortalama hatadan (MAE) belirgin küçük, RMSE ise MAE'den de büyük:
# hataların çoğu küçük, bir kısmı büyük, ve RMSE büyükleri ağır tartıyor. Hata fiyatın yüzdesi olarak tek haneli; R²,
# ₺ fiyatın ilanlar arasındaki değişiminin neredeyse tamamının açıklandığını söylüyor. Erken durdurma katlar arasında
# farklı turlarda duruyor; son tahmin modeli bu sayıların medyanıyla eğitiliyor (5. bölüm). *(Erken durdurma turunun
# puanlanan kattan seçilmesinin kat dışı MAPE'ye etkisi 0,01 puandan küçüktür; `clean-notebooks` dalında iç içe
# çapraz doğrulamayla ölçülmüştür.)*

# %% [markdown]
# ## 2. Tabanlar ve karşılaştırma
#
# **Soru.** Tahmin modeli, bir galericinin yapacağı basit bir hesaba ve başka bir algoritmaya göre nerede?
#
# ### 2.1 İki medyan tabanı
#
# Taban, ilanın fiyatını benzer ilanların medyan fiyatıyla tahmin eden basit bir kural. İki taban var:
#
# - **seri + yıl medyanı**: aynı seri ve aynı model yılı; kaba bir arama.
# - **araç modeli + yıl medyanı**: aynı araç modeli ve aynı model yılı; bir galericinin emsal bakarken yaptığı.
#
# `model.median_baseline` medyanları her katta yalnız eğitim kısmından hesaplar; katlar tahmin modelininkilerle aynı,
# yani taban da kat dışı. Bir ilanın hücresi eğitim kısmında yoksa merdiven bir basamak iner: aynı araç modelinin
# (serinin) bütün yılları, o da yoksa bütün eğitim ilanlarının medyanı. Fonksiyon her ilan için kullandığı basamağı da
# verir.

# %%
series_pred, series_rung = model.median_baseline(listings["series"], listings["gb_year"], price, cv_folds)
dealer_pred, dealer_rung = model.median_baseline(listings["model"], listings["gb_year"], price, cv_folds)

VARIANT_TR = {"series_year": "seri + yıl medyanı", "model_year": "araç modeli + yıl medyanı",
              "lightgbm": "tahmin modeli (LightGBM)"}
metric_table({"series_year": series_pred, "model_year": dealer_pred, "lightgbm": base_price}).rename(
    index=VARIANT_TR, columns=METRIC_TR)

# %% [markdown]
# ### 2.2 Merdivenin basamakları
#
# Araç modeli + yıl medyanı hangi basamakta kaç ilanı tahmin ediyor ve her basamakta ne kadar yanılıyor?

# %%
RUNG_TR = {"key_year": "araç modeli + yıl", "key": "araç modeli, bütün yıllar", "overall": "bütün eğitim ilanları"}

rungs = pd.DataFrame({rung: {"n": (dealer_rung == rung).sum(),
                             **model.price_metrics(price[dealer_rung == rung], dealer_pred[dealer_rung == rung])}
                      for rung in RUNG_TR}).T
rungs.insert(1, "share", 100 * rungs["n"] / len(price))
rungs[["n", "share", "mape", "mae", "r2"]].round({"share": 2, "mape": 2, "mae": 0, "r2": 4}).astype(
    {"n": int, "mae": int}).rename(index=RUNG_TR, columns={"n": "ilan", "share": "pay (%)", **METRIC_TR}).rename_axis(
    "basamak")

# %% [markdown]
# **Ne görüyoruz.** İki taban da tahmin modelinin çok gerisinde; araç modeli + yıl medyanı seri + yıl medyanından biraz
# iyi. Araç modeli + yıl medyanı ilanların çok büyük kısmını kendi hücresinden tahmin ediyor. Merdiven her indiğinde
# hata belirgin büyüyor; en alt basamakta R² eksi, yani bu ilanlarda bütün eğitim ilanlarının medyanı, bu ilanların
# kendi ortalamasını tahmin etmekten de kötü. Emsali olmayan araçta taban zaten zayıf.
#
# ### 2.3 Emsal
#
# Bir ilanın **emsali**, aynı araç modelinden ve aynı model yılından başka bir ilan. Bütün ilanlarda (araç modeli, model
# yılı) hücrelerinin büyüklüğü, ilanın kendisi dahil: tek ilanlı hücredeki ilanın hiç emsali yok, 5'ten az ilanlı
# hücre **ince**, en az 5 ilanlı hücre (en az 4 emsal) **emsalli**. Son satır, 2.2'deki merdivenin kendi hücresini
# eğitim kısmında bulamayıp bir basamak indiği ilanların payı: iki ilanlı bir hücrenin iki ilanı aynı kata düşerse
# hücre eğitimde yoktur.

# %%
MIN_COMPS = 5
cell_size = listings.groupby(["model", "gb_year"])["price"].transform("size")
n_cells = listings.groupby(["model", "gb_year"]).ngroups
coverage = pd.Series({"singleton_pct": 100 * (cell_size == 1).mean(), "thin_pct": 100 * (cell_size < MIN_COMPS).mean(),
                      "comped_pct": 100 * (cell_size >= MIN_COMPS).mean(),
                      "fallback_pct": 100 * (dealer_rung != "key_year").mean()})
print("(araç modeli, model yılı) hücresi:", n_cells)

coverage.round(2).rename({"singleton_pct": "emsalsiz ilan", "thin_pct": "ince hücredeki ilan",
                          "comped_pct": "emsalli hücredeki ilan", "fallback_pct": "merdivenin indiği ilan"}).to_frame(
    "ilanların payı (%)")

# %% [markdown]
# ### 2.4 Aynı ilanlarda karşılaştırma
#
# 2.1'deki taban hatası merdivenin alt basamaklarını da içeriyor; oralarda taban zaten zayıf. Adil bir karşılaştırma
# için yalnız tabanın kendi (araç modeli, model yılı) hücresini eğitim kısmında bulduğu ilanlar: aynı ilanlarda tabanın
# ve tahmin modelinin MAE'si, aradaki fark ve farkın tabana oranı.

# %%
own_cell = dealer_rung == "key_year"
same = pd.Series({"listings": own_cell.sum(), "share_pct": 100 * own_cell.mean(),
                  "baseline_mae": np.abs(price - dealer_pred)[own_cell].mean(),
                  "model_mae": np.abs(price - base_price)[own_cell].mean()})
same["gap"] = same["baseline_mae"] - same["model_mae"]
same["improvement_pct"] = 100 * same["gap"] / same["baseline_mae"]

same.to_frame("own_cell").T.round({"share_pct": 2, "baseline_mae": 0, "model_mae": 0, "gap": 0,
                                    "improvement_pct": 1}).astype(
    {"listings": int, "baseline_mae": int, "model_mae": int, "gap": int}).rename(
    index={"own_cell": "hücresi eğitimde bulunan ilanlar"}, columns={
        "listings": "ilan", "share_pct": "ilanların payı (%)", "baseline_mae": "taban MAE (₺)",
        "model_mae": "tahmin modeli MAE (₺)", "gap": "fark (₺)", "improvement_pct": "iyileşme (%)"})

# %%
GROUPS_SHOWN = {"all": "bütün ilanlar", "own_cell": "hücresi eğitimde bulunan ilanlar"}
masks = {"all": np.ones(len(price), dtype=bool), "own_cell": own_cell}
positions = np.arange(len(masks))

fig, ax = plt.subplots(figsize=(6.4, 3.4))
for i, (label, pred) in enumerate([("araç modeli + yıl medyanı", dealer_pred), ("tahmin modeli", base_price)]):
    mae = [np.abs(price - pred)[mask].mean() / 1e3 for mask in masks.values()]
    ax.bar(positions + (i - 0.5) * 0.38, mae, width=0.38, label=label)
ax.set_xticks(positions, [GROUPS_SHOWN[name] for name in masks])
ax.set_ylabel("ortalama mutlak hata (bin ₺)")
ax.set_ylim(0, 1.3 * np.abs(price - dealer_pred).mean() / 1e3)
ax.set_title("Ortalama mutlak hata: araç modeli + yıl medyanı ve tahmin modeli", fontsize=10)
ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
fig.tight_layout()
plt.show()

# %% [markdown]
# **Ne görüyoruz.** İlanların çoğunun emsali var; emsalsiz ve ince hücredeki ilanlar küçük bir pay. Taban kendi
# hücresini bulduğu ilanlarda da tahmin modelinin belirgin gerisinde: 2.1'deki fark merdivenin alt basamaklarından
# gelmiyor. Aynı araç modeli ve aynı model yılı içinde de ilanlar kilometrede ve hasarda ayrılıyor; medyan bunları
# görmüyor, tahmin modeli görüyor.
#
# ### 2.5 CatBoost
#
# Tahmin modeli başka bir karar ağacı kütüphanesiyle, CatBoost'la, iki biçimde karşılaştırılıyor; katlar aynı:
#
# - **CatBoost, aynı matrislerde** (`model.oof_catboost`): LightGBM'in kat matrisleri (1.2), kategorikler CatBoost'a
#   kategorik olarak bildiriliyor. Girdi aynı olduğu için adil karşılaştırma bu.
# - **CatBoost, kendi metin işleyişiyle** (`model.oof_catboost_native`): TF-IDF ve SVD yok; araç modeli ve seri adı ham
#   metin olarak veriliyor, CatBoost onları kendisi sayıya çeviriyor.
#
# İki CatBoost da aynı ayarla (`model.CB_PARAMS`), sabit 500 turla eğitiliyor; erken durdurma yok.
# Kat dışı koşumlar önbellekten; karşılaştırma tablosunda tabanlar ve tahmin modeli de var:

# %%
print("CatBoost ayarları:", model.CB_PARAMS)
cb_svd = cache.load_or_run(model.oof_catboost, model_table, cv_folds)
cb_native = cache.load_or_run(model.oof_catboost_native, model_table, cv_folds)

VARIANT_TR.update({"catboost": "CatBoost, aynı matrislerde", "catboost_native": "CatBoost, kendi metin işleyişiyle"})
comparison = metric_table({"series_year": series_pred, "model_year": dealer_pred, "lightgbm": base_price,
                           "catboost": np.expm1(cb_svd), "catboost_native": np.expm1(cb_native)})
comparison.rename(index=VARIANT_TR, columns=METRIC_TR)

# %% [markdown]
# **Ne görüyoruz.** LightGBM ile aynı matrislerdeki CatBoost pratikte eşit: fark küçük ve ölçüden ölçüye yön
# değiştiriyor; R² dört haneye kadar aynı. Kendi metin işleyişiyle CatBoost ikisinin biraz gerisinde: bu veride ad
# parçalarının TF-IDF + SVD'si, CatBoost'un araç modeli ve seri adını kendisinin sayıya çevirmesinden biraz daha çok
# bilgi taşıyor. Karşılaştırma tam eşit koşullarda değil: LightGBM erken durduruluyor, CatBoost sabit turla eğitiliyor.
# Bu defter ve sonrakiler boyunca tahmin modeli LightGBM; servis edilen de o (5. bölüm).

# %% [markdown]
# ## 3. Marka ablasyonu
#
# **Soru.** Seri ve araç modeli bilinince marka tahmin modeline bir şey katıyor mu? 2. defterde marka araç modelinden ve
# seriden tamamen okunuyordu (Theil's U); burada aynı soru tahmin modelinin hatasıyla soruluyor.
#
# Ablasyon: tahmin modeli yalnız kimlik kolonları değiştirilerek yeniden kuruluyor; öteki öznitelikler, katlar ve
# ayarlar temel koşumla aynı. Üç kol:
#
# - **yalnız marka**: araç modeli, seri ve segment çıkarılıyor. Segment de çıkıyor, çünkü seriden ve araç modeli adından
#   türetiliyor (2. defter, 2. bölüm); kalsaydı seri bilgisinin bir kısmı içeride kalırdı.
# - **seri + araç modeli**: marka çıkarılıyor.
# - **marka + seri + araç modeli**: bütün öznitelikler, yani temel koşum; aynı kayıt okunuyor.
#
# `model.oof_lightgbm`'in `drop` argümanı çıkarılan öznitelikler; bilinmeyen bir ad verilirse durur.

# %%
ARMS = {"brand_only": ["model", "series", "segment"], "series_model": ["brand"], "brand_series_model": []}
ARMS_TR = {"brand_only": "yalnız marka", "series_model": "seri + araç modeli",
           "brand_series_model": "marka + seri + araç modeli (temel koşum)"}

arms = {name: cache.load_or_run(model.oof_lightgbm, model_table, cv_folds, drop=drop) for name, drop in ARMS.items()}

arm_table = metric_table({name: np.expm1(run["pred_log"]) for name, run in arms.items()})
arm_table["trees"] = [" ".join(map(str, run["trees"])) for run in arms.values()]
arm_table.rename(index=ARMS_TR, columns={**METRIC_TR, "trees": "ağaç, kat kat"}).rename_axis("kol")

# %% [markdown]
# **Ne görüyoruz.** Yalnız marka verilince hata belirgin büyüyor: aracın kimliği markadan değil, seriden ve araç
# modelinden geliyor. Seri ve araç modelinin üzerine marka eklemek hatayı neredeyse hiç değiştirmiyor: yuvarlanmış
# ölçülerde yalnız MAE'nin son hanesi oynuyor, erken durdurma da aynı turlarda duruyor. Bu bir ölçümden çok verinin
# tanımı: her seri tek bir markaya ait (2. defter, 1.1), marka seriden okunabiliyor.

# %% [markdown]
# ## 4. Öznitelik katkısı: LOFO
#
# **Soru.** Bir öznitelik (ya da bir öznitelik grubu) çıkarılıp tahmin modeli aynı katlar ve ayarlarla yeniden
# kurulunca kat dışı hata ne kadar büyüyor? Bu yöntemin adı LOFO (leave one feature out). Ölçtüğü şey, o öznitelik
# yokken geri kalanların telafi edemediği kısım; özniteliğin tahmin modelinde ne kadar kullanıldığı değil. Ana ölçü
# RMSE farkı (₺), yanında MAPE farkı (puan); ikisi de "çıkarılmış eksi temel koşum", artı işaret hatanın büyüdüğü demek.
#
# Altı kategorik öznitelik (marka, kasa tipi, çekiş, segment, vites, yakıt) tek tek çıkarılmıyor (2026-09-25 kararı);
# markanın katkısı 3. bölümde. Öteki taraftan tahmin modelinde olmayan dört ham kolon (`kb_color`, `kb_seller_type`,
# `kb_trade_available`, `gb_warranty_status`) `clean-notebooks` dalında plasebo kontrollü ekleme sınamasıyla
# ölçüldü: son üçü hatayı ölçülebilir biçimde değiştirmedi, renk MAPE'yi ~0,04 puan iyileştirdi; servis edilen
# tahmin modelinden ayrılmamak için dört kolon da eklenmedi.

# %%
GROUPS = {"engine": ["power_hp_val", "engine_cc_val"],
          "damage": ["roof_state", "hood_state", "trunk_state", "door_changed", "door_painted", "door_local",
                     "fender_changed", "fender_painted", "fender_local", "bumper_changed", "bumper_painted",
                     "bumper_local", "is_heavy_damaged"],
          "model_series": ["model", "series"]}

REMOVALS = {column: [column] for column in data.NUM}
for members in GROUPS.values():
    REMOVALS.update({column: [column] for column in members if column not in REMOVALS})
REMOVALS.update(GROUPS)

lofo = {name: cache.load_or_run(model.oof_lightgbm, model_table, cv_folds, drop=drop)
        for name, drop in REMOVALS.items()}

lofo_rows = {}
for name, run in lofo.items():
    removed = model.price_metrics(price, np.expm1(run["pred_log"]))
    lofo_rows[name] = {"kind": "group" if name in GROUPS else "single",
                       "d_rmse": removed["rmse"] - base_metrics["rmse"],
                       "d_mape": removed["mape"] - base_metrics["mape"]}
lofo_table = pd.DataFrame(lofo_rows).T.sort_values("d_rmse", ascending=False)

damage_singles = lofo_table.loc[GROUPS["damage"], ["d_rmse", "d_mape"]].astype(float).sum()
print(f"Hasar kolonları tek tek çıkınca artışların toplamı: ΔRMSE {damage_singles['d_rmse']:,.0f} ₺, "
      f"ΔMAPE {damage_singles['d_mape']:.3f} puan")

REMOVAL_TR = {"vehicle_age": "yaş", "gb_mileage": "km", "power_hp_val": "güç", "engine_cc_val": "hacim",
              "door_changed": "kapı değişen", "door_painted": "kapı boyalı", "door_local": "kapı lokal",
              "fender_changed": "çamurluk değişen", "fender_painted": "çamurluk boyalı",
              "fender_local": "çamurluk lokal", "bumper_changed": "tampon değişen", "bumper_painted": "tampon boyalı",
              "bumper_local": "tampon lokal", "is_heavy_damaged": "ağır hasar", "roof_state": "tavan durumu",
              "hood_state": "kaput durumu", "trunk_state": "bagaj durumu", "model": "araç modeli adı",
              "series": "seri adı", "engine": "motor grubu (güç + hacim)", "damage": "hasar grubu (13 kolon)",
              "model_series": "araç modeli + seri adı"}   # çıkarma kimliği -> gösterilen ad

FLAT = ["gb_mileage", "vehicle_age", "damage", "model_series", "engine"]
SHOWN_LOFO = FLAT + ["is_heavy_damaged", "model", "series", "power_hp_val"]
shown = lofo_table.loc[SHOWN_LOFO].assign(
    d_rmse=lofo_table.loc[SHOWN_LOFO, "d_rmse"].astype(float).round().astype(int),
    d_mape=lofo_table.loc[SHOWN_LOFO, "d_mape"].astype(float).round(3),
    kind=lofo_table.loc[SHOWN_LOFO, "kind"].map({"single": "tek", "group": "grup"}))
shown.rename(index=REMOVAL_TR, columns={"kind": "tür", "d_rmse": "ΔRMSE (₺)", "d_mape": "ΔMAPE (puan)"}).rename_axis(
    "çıkarılan")

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.0), sharey=True)
labels = [REMOVAL_TR[name] for name in FLAT]
axes[0].barh(labels, lofo_table.loc[FLAT, "d_rmse"].astype(float) / 1e3)
axes[1].barh(labels, lofo_table.loc[FLAT, "d_mape"].astype(float), color="tab:orange")
axes[0].set_xlabel("ΔRMSE (bin ₺)")
axes[1].set_xlabel("ΔMAPE (puan)")
axes[0].invert_yaxis()
fig.suptitle("LOFO: çıkarılınca kat dışı hata ne kadar büyüyor (çakışmayan çıkarmalar)", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Ne görüyoruz.** Km ve yaş çıkınca hata en çok büyüyor, iki ölçüde de: onların bilgisini başka hiçbir öznitelik
# taşımıyor. Hasar grubu bütün olarak çıkınca hata, hasar kolonları tek tek çıkarıldığında görülen artışların
# toplamından fazla büyüyor: hasar kolonları birbirinin yerini kısmen tutuyor (tek başına en çok taşıyanı ağır hasar
# kaydı). Araç modeli adı tek başına çıkınca hata belirgin büyüyor, seri adı tek başına çıkınca az: seri araç
# modelinin kaba hâli. Motor grubu ve güç tek başına çıktığında fark gürültü düzeyinde kalıyor: motor bilgisi büyük
# ölçüde araç modelinin adında.

# %% [markdown]
# ## 5. Son tahmin modeli
#
# **Soru.** Servis edilen tahmin modeli nasıl eğitiliyor?
#
# Son tahmin modeli bütün ilanlarla eğitiliyor. Matris bir katınkiyle aynı biçimde kuruluyor, yalnız kategori kodları ve
# TF-IDF + SVD bütün ilanlardan öğreniliyor. Ayarlar aynı; tek fark ağaç sayısı. Bütün ilanlar eğitimde olduğu için
# erken durdurmanın bakacağı bir doğrulama kısmı yok; ağaç sayısı, 1.4'teki beş katta erken durdurmanın seçtiği ağaç
# sayılarının medyanı. `model.fit_final` bunu yapar; önbellekten:

# %%
final_trees = int(np.median(base["trees"]))
final = cache.load_or_run(model.fit_final, model_table, final_trees)
print("Katların ağaç sayısı:", base["trees"], "| medyan:", final_trees)
print("Son tahmin modeli:", final.booster_.num_trees(), "ağaç; matris (satır, kolon):", (len(model_table),
                                                                                        final.n_features_in_))

column_kinds(final.feature_name_, categorical).rename(KIND_TR).rename_axis("kolon türü").rename("kolon").to_frame()

# %% [markdown]
# **Ne görüyoruz.** Son tahmin modeli katların seçtiği ağaç sayılarının ortadakiyle eğitildi. Matrisi bir katın
# matrisiyle aynı kolonlardan oluşuyor (1.2): aynı kategorik ve sayısal kolonlar, araç modeli ve seri adının aynı sayıda
# SVD kolonu; yalnız kodlar ve SVD bütün ilanlardan öğrenildi.
#
# Bu tahmin modelini servis dosyasına yazmak bu defterin işi değil, dışa aktarım aşamasının; bu defter hiçbir servis
# dosyası yazmaz. Aracın tahmin aralığı, isabet olasılığı ve emsal tablosu 4. defterde.

# %% [markdown]
# ## Özet
#
# - **Tahmin modeli (1):** LightGBM, log fiyat üzerinde, ortak beş katta. Kategorik kodlar ve araç modeli ile seri
#   adının TF-IDF + SVD'si her katta yalnız eğitim kısmından kuruluyor; ağaçlar erken durdurmayla. Kat dışı hata
#   tipik ilanda küçük; birkaç büyük hata RMSE'yi büyütüyor.
# - **Tabanlar ve karşılaştırma (2):** araç modeli + yıl medyanı tahmin modelinin çok gerisinde, kendi hücresini bulduğu
#   ilanlarda da; emsal yoksa taban çöküyor. Aynı matrislerdeki CatBoost pratikte eşit, kendi metin işleyişiyle biraz
#   geride.
# - **Marka (3):** seri ve araç modeli bilinince marka bir şey katmıyor; yalnız marka çok daha kötü.
# - **LOFO (4):** en çok km ve yaş taşıyor, sonra hasar grubu ve araç modelinin adı. Hasar kolonları birbirinin
#   yerini kısmen tutuyor; motor bilgisi büyük ölçüde araç modelinin adında.
# - **Son tahmin modeli (5):** bütün ilanlarla, katlarda seçilen ağaç sayılarının medyanıyla, erken durdurmasız.

# %% [markdown]
# ## Başlık sayıları
#
# Defterin sayıları tek tabloda, her biri hesaplandığı bölümle. Anahtarlar kod adı olduğu için İngilizce; sayılar
# yukarıdaki tablolardaki gibi yuvarlandı. ₺ sayıları tam ₺, MAPE iki hane.

# %%
rows = [
    ("lightgbm_mae", int(comparison.loc["lightgbm", "mae"]), "tahmin modeli: MAE (₺)", "1.4"),
    ("lightgbm_rmse", int(comparison.loc["lightgbm", "rmse"]), "tahmin modeli: RMSE (₺)", "1.4"),
    ("lightgbm_mape", float(comparison.loc["lightgbm", "mape"]), "tahmin modeli: MAPE (%)", "1.4"),
    ("lightgbm_r2", float(comparison.loc["lightgbm", "r2"]), "tahmin modeli: R²", "1.4"),
    ("cv_trees", " ".join(map(str, base["trees"])), "erken durdurmanın seçtiği ağaç, kat kat", "1.4"),
    ("series_year_mape", float(comparison.loc["series_year", "mape"]), "seri + yıl medyanı: MAPE (%)", "2.1"),
    ("model_year_mae", int(comparison.loc["model_year", "mae"]), "araç modeli + yıl medyanı: MAE (₺)", "2.1"),
    ("model_year_mape", float(comparison.loc["model_year", "mape"]), "araç modeli + yıl medyanı: MAPE (%)", "2.1"),
    ("comparable_cells", n_cells, "(araç modeli, model yılı) hücresi", "2.3"),
    ("no_comparable_pct", float(round(coverage["singleton_pct"], 2)), "emsalsiz ilan (%)", "2.3"),
    ("ladder_fallback_pct", float(round(coverage["fallback_pct"], 2)), "merdivenin indiği ilan (%)", "2.3"),
    ("same_listing_improvement_pct", float(round(same["improvement_pct"], 1)),
     "hücresi bulunan ilanlarda tahmin modelinin tabana göre MAE iyileşmesi (%)", "2.4"),
    ("catboost_mape", float(comparison.loc["catboost", "mape"]), "CatBoost, aynı matrislerde: MAPE (%)", "2.5"),
    ("catboost_native_mape", float(comparison.loc["catboost_native", "mape"]),
     "CatBoost, kendi metin işleyişiyle: MAPE (%)", "2.5"),
    ("brand_only_mae", int(arm_table.loc["brand_only", "mae"]), "yalnız marka: MAE (₺)", "3"),
    ("brand_only_mape", float(arm_table.loc["brand_only", "mape"]), "yalnız marka: MAPE (%)", "3"),
    ("series_model_mae", int(arm_table.loc["series_model", "mae"]), "seri + araç modeli: MAE (₺)", "3"),
]
rows += [(f"lofo_d_rmse_{name}", int(round(float(lofo_table.loc[name, "d_rmse"]))),
          f"LOFO, {REMOVAL_TR[name]} çıkınca: ΔRMSE (₺)", "4") for name in FLAT]
rows += [
    ("final_trees", final_trees, "son tahmin modelinin ağaç sayısı", "5"),
]
headline = {key: value for key, value, _, _ in rows}

headline_table = pd.DataFrame(rows, columns=["key", "value", "description", "section"], dtype=object).set_index("key")
headline_table[["value", "section", "description"]].rename_axis("anahtar").rename(
    columns={"value": "değer", "section": "bölüm", "description": "ne"})
