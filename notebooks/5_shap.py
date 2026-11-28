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
# # 5. Tahmin modeli bir tahmini nasıl kuruyor
#
# **Bu defter.** 3. defterin tahmin modeli bir ilanın fiyatını tahmin ederken hangi özniteliğe ne kadar dayanıyor?
# SHAP bir tahmini parçalarına ayırır: bir taban değer ve her özniteliğin katkısı; parçaların toplamı tahmindir. Önce
# her ilanı, onu eğitimde hiç görmemiş kat modeliyle açıklıyoruz ve tek bir ilanın tahminini parça parça kuruyoruz.
# Sonra bütün ilanlarda hangi özniteliğin ne kadar pay aldığına, katkının hangi yöne ve hangi biçimde değiştiğine
# bakıyoruz. Son bölüm aynı doğrulukta üç tahmin modelini yan yana koyuyor: payların hangisi tahmin modelinden tahmin
# modeline değişiyor, hangisi değişmiyor.
#
# | bölüm | soru |
# |---|---|
# | Kurulum ve veri | Hangi ilanlarla ve hangi kat dışı tahminlerle çalışıyoruz? |
# | 1. Kat dışı SHAP | SHAP neyi ölçer; her ilan onu görmemiş kat modeliyle nasıl açıklanıyor? |
# | 2. Bir ilanın tahmini | Tipik büyüklükte hata yapılan bir ilanın tahmini parça parça nasıl kuruluyor? |
# | 3. Tahmin modeli neye dayanıyor | Hangi öznitelik ne kadar pay alıyor; gruplama ne değiştiriyor; sıra sabit mi? |
# | 4. Yön ve biçim | Yaş, km ve güç tahmini hangi yöne ve hangi biçimde itiyor; yaş ile km birlikte nasıl çalışıyor? |
# | 5. Üç tahmin modeli | Aynı doğrulukta üç tahmin modeli payları nasıl bölüyor? |
# | Özet | Defterin gösterdikleri |
# | Başlık sayıları | Defterin sayıları, hesaplandıkları bölümle, tek tabloda |
#
# Defter veritabanını yalnız okur. Yazdığı tek yer kendi önbelleği (`data/cache/`, 3. ve 4. defterle ortak). İlan
# numaraları (`ad_id`) hiçbir çıktıda gösterilmez; satıcıların yazdığı metinler bu defterde hiç okunmaz. 2. bölümün
# örnek ilanı bir kuralla seçiliyor ve yalnız öznitelikleri gösteriliyor. Sonuçların sayıları metinde yazılmaz, hücre
# çıktılarında görünür; metin neye bakılacağını ve ne görüldüğünü söyler.

# %% [markdown]
# > **Terimler** (araç modeli, tahmin modeli, ilan ve öznitelik 1. defterdeki; log fiyat 2. defterdeki; kat, kat dışı,
# > temel koşum ve son tahmin modeli 3. defterdeki; artık 4. defterdeki anlamıyla)
# >
# > - **katkı** (SHAP değeri): bir özniteliğin bir ilanın log tahminine eklediği miktar. Artı katkı tahmini yukarı,
# >   eksi katkı aşağı iter. Katkılar log ölçekte toplanır, fiyatta çarpan olur: φ katkısı tahmini e^φ ile çarpar.
# > - **taban değer**: tahmin modelinin hiçbir özniteliği bilmeden vereceği log tahmin; LightGBM'de tahmin modelinin
# >   eğitim ilanlarındaki log tahminlerinin ortalaması (CatBoost'ta buna çok yakın). Taban değer + bütün katkılar =
# >   ilanın log tahmini.
# > - **kalem**: katkısı ayrı okunan bir öznitelik. Araç modeli ve seri adı tahmin modeline 170 SVD kolonu olarak
# >   giriyor (3. defter, 1.2); tek bir SVD kolonunun anlamı yok, bu kolonların katkısı her ilanda toplanıp araç modeli
# >   adı ve seri adı diye iki kalem olur. Tablolarda ikisi birlikte tek kalem: **ad**.
# > - **ortalama |katkı|**: bir kalemin katkısının mutlak değerinin bütün ilanlardaki ortalaması; kalemin tahminleri
# >   ortalamadan ne kadar uzağa ittiğinin ölçüsü. **Pay**: bu değerin bütün kalemlerinkinin toplamına oranı.
# > - **grup**: birden çok kalem (ör. motor: güç + hacim). Grubun katkısı her ilanda üyelerinin katkılarının işaretli
# >   toplamı; grubun değeri bu toplamın ortalama |·|'sı (3.3).

# %% [markdown]
# ## Kurulum ve veri
#
# İlk hücre kütüphaneleri ve `lib` klasöründen bu defterin modüllerini yükler: `data`, `folds`, `model` ve `cache` (1.
# ve 3. defter), `errors` (artık; 4. defter), `shap_tools` (katkıların ağır hesabı) ve `shap_summary` (gruplar, özetler
# ve iki grafik). Her modülün ne yaptığı kullanıldığı yerde anlatılıyor.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.tree import DecisionTreeRegressor

from lib import cache, data, errors, folds, model, shap_summary, shap_tools

pd.set_option("display.max_colwidth", None)   # uzun etiketler tablolarda kesilmesin

# %% [markdown]
# Defter 3. defterin ilan tablosuyla ve temel koşumun kat dışı tahminleriyle çalışır. `model.base_oof` temel koşumun
# (3. defter, 1.4: bütün öznitelikler, ortak beş kat) kat dışı tahminlerini önbellekten okur; tahmin modeli yeniden
# eğitilmez. Her ilan için log tahmini, ₺ tahmini ve ilanın katını (1–5) verir.

# %%
listings = data.add_features(data.load_rows())
model_table = listings[data.FEATURES + ["price"]]
cv_folds = folds.make_folds(len(model_table))
oof = model.base_oof(listings)
price = listings["price"].to_numpy(dtype=float)
print("İlanlar:", len(listings), "| öznitelik:", len(data.FEATURES), "| katlar:",
      np.bincount(oof["fold"].to_numpy())[1:].tolist())

# %% [markdown]
# ## 1. Kat dışı SHAP
#
# **Soru.** SHAP neyi ölçer, ve her ilanı açıklayan tahmin modeli hangisi?
#
# ### 1.1 SHAP neyi ölçer, neyi ölçmez
#
# SHAP eğitilmiş bir tahmin modelinin tek bir tahminini parçalara ayırır: bu ilanda yaş tahmini şu kadar aşağı çekti,
# güç şu kadar yukarı itti; taban değer ile parçaların toplamı tahmini tam verir. Tahmin modeli yeniden eğitilmez. 3.
# defterdeki LOFO (4.1) başka bir soru soruyor: bir öznitelik çıkarılıp tahmin modeli yeniden kurulunca hata ne kadar
# büyüyor. LOFO "bu öznitelik olmasaydı ne kaybedilirdi"yi, SHAP "eğitilmiş tahmin modeli bu özniteliği ne kadar
# kullanıyor"u ölçer. Birbirinin yerini tutan iki öznitelikte LOFO'nun kaybı küçük kalır, SHAP ise payı ikisine
# bölüştürür.
#
# SHAP tahmin modelinin ne yaptığını anlatır, fiyatın neden öyle olduğunu değil. Bir özniteliğin katkısı, tahmin
# modelinin o bilgiyi nasıl kullandığıdır; birlikte değişen öznitelikler (yaş ile km gibi) payı aralarında bölüşür ve
# bölüşüm tahmin modeline bağlıdır (5. bölüm). Öteki öznitelikler sabitken bir özniteliğin fiyatla ilişkisi 2.
# defterin hedonik regresyonunda ölçülüyor.
#
# **Hesap.** Katkılar ağaç modellerinin TreeSHAP'iyle, kesin olarak hesaplanıyor (örnekleme ve yaklaşıklık yok):
# LightGBM bunu kendisi veriyor (`predict(..., pred_contrib=True)`). shap kütüphanesinin `TreeExplainer`'ı LightGBM'de
# ve CatBoost'ta varsayılan kipinde (ağaç yolu, `tree_path_dependent`) aynı fonksiyonu çağırıyor; iki yolun aynı
# sayıları verdiğini `tests/lib/test_shap_tools.py` sınıyor. Bu kipte bir özniteliğin "bilinmemesi", ağacın o
# özniteliğe göre bölündüğü yerde iki dala, eğitim ilanlarının o dallara düşme oranıyla gitmek demek.
#
# ### 1.2 Her ilanı onu görmemiş kat modeli açıklıyor
#
# Son tahmin modeli bütün ilanlarla eğitildi; onunla açıklanan bir ilan eğitimde görülmüş bir ilandır. 4. defterdeki
# hataları ise kat modelleri yaptı: her ilanın kat dışı tahmini, o ilanı eğitimde görmemiş kat modelinden. Bu yüzden
# her ilan kendi kat modeliyle açıklanıyor. `shap_tools.oof_shap` temel koşumun beş kat modelini aynı matrislerle ve
# ayarlarla yeniden kurar (3. defter, 1.2–1.4); her kat modeli yalnız kendi doğrulama kısmını açıklar. Yeniden kurulan
# tahminler temel koşumunkilerle bit bit aynı değilse, ya da taban değer + katkılar tahmini vermiyorsa durur. Katkıları
# kalem başına döndürür; adın 170 SVD kolonunun katkısı her ilanda işaretli olarak toplanmış. Önbellekten:

# %%
explained = cache.load_or_run(shap_tools.oof_shap, model_table, cv_folds, oof["pred_log"].to_numpy())
values = explained["values"]
fold = explained["fold"]
svd_count = sum(column.startswith(("model_", "series_")) for column in explained["abs_mean"].index)
print("Kalem:", values.shape[1], "| adın SVD kolonu:", svd_count)
print(f"Taban değer + katkılar ile kat dışı log tahmin arasındaki en büyük fark: {explained['additivity']:.1e}")

per_fold = pd.DataFrame({"n": np.bincount(fold)[1:], "trees": explained["trees"],
                         "base": [explained["base"][fold == k][0] for k in range(1, folds.N_FOLDS + 1)]},
                        index=range(1, folds.N_FOLDS + 1))
per_fold["base_price"] = np.expm1(per_fold["base"]).round(-3).astype(int)
per_fold.round({"base": 4}).rename(columns={"n": "açıklanan ilan", "trees": "ağaç", "base": "taban değer (log)",
                                            "base_price": "taban değerin ₺ karşılığı"}).rename_axis("kat")

# %% [markdown]
# **Ne görüyoruz.** Beş kat modelinin ağaç sayıları temel koşumunkilerle aynı (3. defter, 1.4) ve fonksiyon durmadı:
# yeniden kurulan kat modelleri temel koşumun kat dışı tahminlerini bit bit veriyor. Taban değer ile katkıların toplamı
# her ilanda tahmini kayan nokta hassasiyetinde veriyor. Her kat modelinin kendi taban değeri var, çünkü her biri başka
# ilanlarla eğitildi; aralarındaki fark küçük. Taban değerin ₺ karşılığı log tahminlerin ortalamasının karşılığı, yani
# tahminlerin geometrik ortalaması; tipik bir ilanın fiyatı diye okunmamalı.

# %% [markdown]
# ## 2. Bir ilanın tahmini
#
# **Soru.** Tek bir ilanın tahmini taban değerden başlayarak nasıl kuruluyor?
#
# **Örnek ilan nasıl seçildi.** Elle seçilmedi. Kural: ilanlar kat dışı |artığa| (4. defterdeki yüzde hata) göre
# sıralanınca ortadaki ilan; ilan sayısı çift olduğu için ortadaki iki ilandan |artığı| küçük olanı
# (`shap_summary.median_listing`; aynı |artığı| taşıyan ikinci bir ilan olsaydı durur, seçim satır sırasına kalmaz).
# Tahmin modelinin tipik büyüklükte hata yaptığı bir ilan: ne uç bir vaka ne kusursuz bir tahmin. İlanın ₺ hatasının
# ilanlar arasındaki yeri de yazdırılıyor. Gösterilen yalnız öznitelikleri, fiyatı ve tahmini.

# %%
abs_resid = np.abs(errors.residual_pct(price, oof["pred_price"].to_numpy()))
chosen = shap_summary.median_listing(abs_resid)
example = listings.iloc[chosen]
lira_gap = np.abs(price - oof["pred_price"].to_numpy())
print(f"|artık|: %{abs_resid[chosen]:.2f} (bütün ilanların medyanı %{np.median(abs_resid):.2f}) | ₺ hatası "
      f"{lira_gap[chosen]:,.0f}; ilanların %{100 * (lira_gap < lira_gap[chosen]).mean():.1f}'inde ₺ hatası daha küçük")

# %% [markdown]
# İlanın öznitelikleri, gösterilen adlarıyla:

# %%
ITEM_TR = {"brand": "marka", "kb_body_type": "kasa tipi", "kb_drivetrain": "çekiş", "segment": "segment",
           "kb_transmission": "vites", "kb_fuel": "yakıt", "roof_state": "tavan durumu", "hood_state": "kaput durumu",
           "trunk_state": "bagaj durumu", "vehicle_age": "yaş", "gb_mileage": "km", "power_hp_val": "güç",
           "engine_cc_val": "hacim", "door_changed": "kapı değişen", "door_painted": "kapı boyalı",
           "door_local": "kapı lokal", "fender_changed": "çamurluk değişen", "fender_painted": "çamurluk boyalı",
           "fender_local": "çamurluk lokal", "bumper_changed": "tampon değişen", "bumper_painted": "tampon boyalı",
           "bumper_local": "tampon lokal", "is_heavy_damaged": "ağır hasar kaydı", "model": "araç modeli adı",
           "series": "seri adı", "model_series": "ad (araç modeli + seri)"}   # kalem kimliği -> gösterilen ad
STATE_TR = {"original": "orijinal", "local": "lokal boyalı", "painted": "boyalı", "changed": "değişen"}
UNITS = {"vehicle_age": "yıl", "power_hp_val": "hp", "engine_cc_val": "cm³"}


def shown_value(row, item):
    """Bir ilanda bir kalemin gösterilen değeri: birimli sayı, Türkçe parça durumu ya da ham değer; boş 'boş'."""
    if item == "model_series":
        return f"{row['model']} ({row['series']})"
    value = row[item]
    if item in data.NUM:
        if pd.isna(value):
            return "boş"
        number = f"{value:,.0f}".replace(",", ".")
        return f"{number} km" if item == "gb_mileage" else f"{number} {UNITS[item]}" if item in UNITS else number
    return "boş" if value == "missing" else STATE_TR.get(value, value)


facts = pd.Series({ITEM_TR[item]: shown_value(example, item) for item in data.CAT + data.NUM + ["model_series"]})
facts["model yılı"] = int(example["gb_year"])
facts["ilan fiyatı (₺)"] = f"{price[chosen]:,.0f}"
facts["kat dışı tahmin (₺)"] = f"{oof['pred_price'].iat[chosen]:,.0f}"
facts.to_frame("örnek ilan").rename_axis("")

# %% [markdown]
# Şelale grafiği: kesikli çizgi ilanın kat modelinin taban değeri, her çubuk bir kalemin katkısı (kırmızı yukarı, mavi
# aşağı), en büyük dokuz kalem kendi çubuğunda, kalan kalemler tek çubukta; düz çizgi ilanın log tahmini. Çubuğun
# yanındaki sayı katkının fiyattaki çarpanı, e^φ.

# %%
FINE = {item: [item] for item in data.CAT + data.NUM}
FINE["model_series"] = ["model", "series"]
fine_values = shap_summary.group_sums(values, FINE)
row_values = fine_values.iloc[chosen]
labels = {item: f"{ITEM_TR[item]} = {shown_value(example, item)}" for item in FINE}
row_base, row_pred = explained["base"][chosen], explained["pred_log"][chosen]

fig, ax = plt.subplots(figsize=(7.8, 4.6))
drawn = shap_summary.waterfall(ax, row_base, row_values, labels, shown=9)
ax.set_xlabel("log fiyat (taban değerden tahmine)")
in_thousands = {name: f"{value / 1e3:,.0f}".replace(",", ".") for name, value in
                {"price": price[chosen], "pred": np.expm1(row_pred)}.items()}
ax.set_title(f"{example['model']} · {int(example['gb_year'])}: ilan fiyatı {in_thousands['price']} bin ₺, kat dışı "
             f"tahmin {in_thousands['pred']} bin ₺", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# Aynı döküm tablo olarak: her kalemin katkısı ve çarpanı, büyükten küçüğe |katkıya| göre; altında dokuzuncudan
# sonraki kalemlerin toplamı ve taban değerden tahmine giden hesap.

# %%
order = row_values.abs().sort_values(ascending=False, kind="stable").index
breakdown = pd.DataFrame({"value": [shown_value(example, item) for item in order],
                          "phi": row_values[order].to_numpy(), "factor": np.exp(row_values[order].to_numpy())},
                         index=[ITEM_TR[item] for item in order])
rest = row_values[order[9:]]
display(breakdown.round({"phi": 4, "factor": 3}).rename(columns={"value": "değer", "phi": "katkı (log)",
                                                                 "factor": "çarpan"}).rename_axis("kalem"))
print(f"Dokuzuncudan sonraki {len(rest)} kalemin toplamı: {rest.sum():+.4f} (×{np.exp(rest.sum()):.3f})")
print(f"Taban değer {row_base:.4f} + katkılar {row_values.sum():+.4f} = {row_base + row_values.sum():.4f} | "
      f"kat dışı log tahmin {row_pred:.4f} | ₺: {np.expm1(row_base):,.0f} × {np.exp(row_values.sum()):.4f} "
      f"≈ {np.expm1(row_pred):,.0f}")

# %% [markdown]
# **Katkılar log ölçekte toplanır, fiyatta çarpılır.** En büyük iki kalem birlikte fiyatı çarpanlarının çarpımıyla
# çarpar; yüzdelerini toplamak, küçük katkılarda az, büyük katkılarda çok yanılır:

# %%
first, second = order[:2]
together = np.exp(row_values[first] + row_values[second])
print(f"{ITEM_TR[first]}: ×{np.exp(row_values[first]):.3f} | {ITEM_TR[second]}: ×{np.exp(row_values[second]):.3f} | "
      f"birlikte ×{together:.3f}, yani %{100 * (together - 1):+.1f}; yüzdelerin toplamı "
      f"%{100 * (np.exp(row_values[first]) - 1) + 100 * (np.exp(row_values[second]) - 1):+.1f} olurdu")

# %% [markdown]
# **Ne görüyoruz.** Tahmin taban değerin üstünde: bu ilanın kalemleri tahmini kat modelinin ortalama tahmininden yukarı
# itiyor. En büyük katkı adın; onu km (aşağı), güç ve segment (yukarı) izliyor. Hasar kalemlerinin her biri küçük. Yaş
# dokuz büyük kalemin arasında değil: ilanın yaşı ilanların ortasına yakın, ve katkı ortalama bir ilana göre farkı
# ölçtüğü için küçük kalıyor (4.3). İlanın ₺ hatası da ilanların ortasına yakın. Tahmin ilan fiyatının biraz üstünde;
# aradaki fark hiçbir çubukta görünmüyor: SHAP tahmini parçalara ayırır, gerçek fiyatı değil. Tahmin modelinin bu
# ilanda neyi bilmediği dökümde yazmaz.

# %% [markdown]
# ## 3. Tahmin modeli neye dayanıyor
#
# **Soru.** Bütün ilanlarda hangi kalem tahminleri en çok oynatıyor?
#
# ### 3.1 Kalemler
#
# Her kalemin ortalama |katkısı| ve payı (`shap_summary.group_importance`; tek üyeli gruplar kalemlerin kendisi, ad
# araç modeli adı ile seri adının toplamı). Ortalama |katkı| bir kalemin tahmini ilanlar arasında ne kadar
# oynattığını ölçer; artı ve eksi katkılar birbirini götürmez.

# %%
fine = shap_summary.group_importance(values, FINE)
fine.round({"value": 4, "share": 1}).rename(index=ITEM_TR, columns={"value": "ortalama |katkı|", "share": "pay (%)"}
                                            ).rename_axis("kalem")

# %% [markdown]
# **Ne görüyoruz.** Yaş tek başına en büyük kalem; güç, km ve ad onu izliyor ve bu dört kalem payın büyük kısmını
# alıyor. Hasar kalemlerinden en büyükleri kaput durumu ve ağır hasar kaydı. Marka ve çekiş sıfıra yakın.
#
# ### 3.2 Gruplar
#
# Birlikte okunan kalemler 3. defterin LOFO'sundaki (4.1) gruplarla toplanıyor: **motor** (güç + hacim), **hasar** (13
# hasar kolonu) ve **ad** (araç modeli + seri adı); öteki kalemler kendi başına. Grubun katkısı her ilanda üyelerinin
# katkılarının işaretli toplamı (3.3). Tabloda her grubun ortalama |katkısı|, payı ve iki ölçü daha:
#
# - **fiyatta tipik etki**: katkının fiyattaki karşılığının, |e^φ − 1|, ilanlar üzerindeki medyanı (%);
# - **aşağı iten**: grubun katkısının eksi olduğu ilanların payı (%).

# %%
DAMAGE = ["roof_state", "hood_state", "trunk_state", "door_changed", "door_painted", "door_local", "fender_changed",
          "fender_painted", "fender_local", "bumper_changed", "bumper_painted", "bumper_local", "is_heavy_damaged"]
GROUPS = {"vehicle_age": ["vehicle_age"], "gb_mileage": ["gb_mileage"],
          "engine": ["power_hp_val", "engine_cc_val"], "damage": DAMAGE, "model_series": ["model", "series"]}
GROUPS.update({item: [item] for item in data.CAT if item not in DAMAGE})      # tavan, kaput, bagaj hasarda
GROUP_TR = {**ITEM_TR, "engine": "motor (güç + hacim)", "damage": "hasar (13 kolon)"}   # grup kimliği -> gösterilen ad


def group_table(table, groups=GROUPS):
    """Grup başına ortalama |katkı|, pay, fiyatta tipik etki (%) ve aşağı iten ilanların payı (%); büyükten küçüğe."""
    out = shap_summary.group_importance(table, groups)
    sums = shap_summary.group_sums(table, groups)
    out["typical"] = 100 * np.abs(np.expm1(sums)).median()
    out["down"] = 100 * (sums < 0).mean()
    return out


GROUP_COLUMNS = {"value": "ortalama |katkı|", "share": "pay (%)", "typical": "fiyatta tipik etki (%)",
                 "down": "aşağı iten (%)"}
groups = group_table(values)
groups.round({"value": 4, "share": 1, "typical": 2, "down": 1}).rename(index=GROUP_TR, columns=GROUP_COLUMNS
                                                                       ).rename_axis("grup")

# %%
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.barh([GROUP_TR[g] for g in groups.index], groups["share"])
for i, share in enumerate(groups["share"]):
    ax.text(share + 0.4, i, f"%{share:.1f}", va="center", fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0, 1.15 * groups["share"].max())
ax.set_xlabel("pay (%), ortalama |katkı|")
ax.set_title("Kat dışı tahminlerde grupların payı", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# Yaş ile km birlikte değişiyor; tahmin modeli payı ikisi arasında bölüştürüyor ve bu bölüşüm tahmin modeline bağlı
# (5.4). İkisinin birlikte katkısı, yani her ilanda iki katkının toplamı, aynı ölçülerle:

# %%
JOINT = {"age_mileage": ["vehicle_age", "gb_mileage"],
         **{g: members for g, members in GROUPS.items() if g not in ("vehicle_age", "gb_mileage")}}
joint = group_table(values, JOINT)
age_mileage = joint.loc["age_mileage"]
print(f"yaş + km: ortalama |katkı| {age_mileage['value']:.4f}, pay %{age_mileage['share']:.1f}, fiyatta tipik etki "
      f"%{age_mileage['typical']:.2f}")

# %% [markdown]
# **Ne görüyoruz.** Gruplarla sıra yaş, motor, km, ad, hasar ve segment; kalan beş grup birlikte küçük bir pay. Fiyatta
# tipik etki aynı sırayı izliyor. Hasar, kasa tipi, vites ve yakıtta "aşağı iten" payı yarının çok altında: bu gruplar
# ilanların çoğunda tahmini biraz yukarı, azında aşağı itiyor. Yaş ile km birlikte payın yarısından fazlası; ikisinin
# birlikte katkısı, ayrı ayrı katkılarından daha sağlam bir sayı (5.4).
#
# ### 3.3 Gruplama kuralı: işaretli toplam
#
# Bir grubun katkısı her ilanda üyelerinin işaretli toplamı, yani grubun o ilandaki net katkısı. Başka bir yol, her
# üyenin ortalama |katkısını| ayrı ayrı alıp toplamak, grubu girdinin kaç parçaya bölündüğüne göre büyütür: üyeler bir
# ilanda birbirini götürdüğü ölçüde parçalara bölmek toplamı şişirir. Bu yüzden eşit derecede geçerli bir özet değil;
# bu defter her yerde işaretli toplamı kullanıyor. Aşağıdaki tablo yalnız bu büyümeyi gösteriyor: aynı grup tek parça
# (işaretli toplam), üyeler düzeyinde ve matris kolonları düzeyinde ayrı ayrı toplanınca.

# %%
abs_mean = explained["abs_mean"]
svd_columns = [column for column in abs_mean.index if column.startswith(("model_", "series_"))]
pieces = pd.DataFrame({
    "model_series": {"one": groups.loc["model_series", "value"], "members": 2,
                     "members_sum": np.abs(values[["model", "series"]]).mean().sum(), "columns": len(svd_columns),
                     "columns_sum": abs_mean[svd_columns].sum()},
    "engine": {"one": groups.loc["engine", "value"], "members": 2,
               "members_sum": np.abs(values[GROUPS["engine"]]).mean().sum(), "columns": 2,
               "columns_sum": abs_mean[GROUPS["engine"]].sum()},
    "damage": {"one": groups.loc["damage", "value"], "members": len(DAMAGE),
               "members_sum": np.abs(values[DAMAGE]).mean().sum(), "columns": len(DAMAGE),
               "columns_sum": abs_mean[DAMAGE].sum()}}).T
pieces["ratio"] = pieces["columns_sum"] / pieces["one"]

pieces.round(4).astype({"members": int, "columns": int}).rename(index=GROUP_TR, columns={
    "one": "işaretli toplam (1 parça)", "members": "üye", "members_sum": "üyelerin ayrı toplamı",
    "columns": "matris kolonu", "columns_sum": "kolonların ayrı toplamı", "ratio": "kolon toplamı / işaretli toplam"}
).rename_axis("grup")

# %% [markdown]
# **Ne görüyoruz.** Motor grubunda iki yol neredeyse aynı. Hasarda ayrı toplam belirgin büyük, adda en büyük: adın SVD
# kolonlarının katkıları bir ilanda büyük ölçüde birbirini götürüyor, kolonlar ayrı ayrı toplanınca ad işaretli
# toplamının iki katını aşıyor; araç modeli adı ve seri adı iki üye olarak toplanınca ise yalnız biraz büyüyor. Ayrı
# toplam "götürmesiz" bir gerçek değer değil, girdinin nasıl bölündüğünün ölçüsü: aynı ad başka sayıda SVD kolonuyla
# verilseydi başka bir sayı çıkardı.
#
# ### 3.4 Katlar arasında
#
# Her kat modeli yalnız kendi katının ilanlarını açıklıyor. Sıralama kattan kata aynı mı? İlk tablo her katta grupların
# sırası (1 en büyük pay) ve bütün ilanlardaki sıra; ikinci tablo her katta paylar.

# %%
fold_shares = pd.DataFrame({k: shap_summary.group_importance(values[fold == k], GROUPS)["share"]
                            for k in range(1, folds.N_FOLDS + 1)}).loc[groups.index]
fold_ranks = fold_shares.rank(ascending=False, method="first").astype(int)
fold_ranks["all"] = range(1, len(groups) + 1)
same_order = int(sum((fold_ranks[k] == fold_ranks["all"]).all() for k in range(1, folds.N_FOLDS + 1)))
print("Sırası bütün ilanlardakiyle aynı olan kat:", same_order, "/", folds.N_FOLDS)

display(fold_ranks.rename(index=GROUP_TR, columns={**{k: f"{k}. kat" for k in fold_shares}, "all": "bütün ilanlar"}
                          ).rename_axis("grup (sıra)"))
fold_shares.round(1).rename(index=GROUP_TR, columns=lambda k: f"{k}. kat").rename_axis("grup (pay, %)")

# %% [markdown]
# **Ne görüyoruz.** Yaş ve motor her katta ilk iki sırada. Km ile ad bir katta yer değiştiriyor; o katın modeli ada
# öteki katlardan daha çok, segmente belirgin daha az pay veriyor. Segment seri ve araç modeli adından türetiliyor (2.
# defter, 2. bölüm): iki kalem aynı bilgiyi taşıyor ve aralarındaki bölüşüm kat modelinden kat modeline oynuyor. En
# küçük iki grup (çekiş ve marka) da bir katta yer değiştiriyor; ikisi de sıfıra yakın. Payları yakın grupların sırası
# tek başına okunmamalı.
#
# ### 3.5 Marka
#
# Markanın payı tablonun en altında. 2. defterde marka araç modelinden ve seriden tamamen okunuyordu (Theil's U, 1.1);
# 3. defterin ablasyonunda (3. bölüm) seri ve araç modelinin üstüne marka eklemek hatayı neredeyse hiç
# değiştirmiyordu.

# %%
print(f"Marka: ortalama |katkı| {groups.loc['brand', 'value']:.5f}, pay %{groups.loc['brand', 'share']:.2f} | "
      f"katkısı 0,01'i aşan ilan: {int((np.abs(values['brand']) > 0.01).sum())}")

# %% [markdown]
# **Ne görüyoruz.** Üç yol aynı yere çıkıyor: bu tahmin modeli markayı ayrıca kullanmıyor; markanın bilgisi araç modeli
# ve seri adının içinde. Bu, markanın fiyatla ilgisiz olduğu demek değil: marka, araç modelini bilen bir tahmin modeline
# yeni bir şey söylemiyor.

# %% [markdown]
# ## 4. Yön ve biçim
#
# **Soru.** Bir özniteliğin değeri artınca katkısı hangi yöne gidiyor, ve bu değişim düzgün mü?
#
# ### 4.1 Yön
#
# Üç sayısal özniteliğin değeri ile kendi katkısı arasındaki sıra korelasyonu (Spearman; boş değerler dışarıda). Eksi
# işaret: değer arttıkça katkı azalıyor.

# %%
DIRECTION = ["vehicle_age", "gb_mileage", "power_hp_val"]
direction = {}
for item in DIRECTION:
    x = listings[item].to_numpy(dtype=float)
    known = np.isfinite(x)
    direction[item] = {"n": int(known.sum()), "rho": spearmanr(x[known], values[item].to_numpy()[known]).statistic}
direction = pd.DataFrame(direction).T

direction.round(4).astype({"n": int}).rename(index=ITEM_TR, columns={"n": "ilan", "rho": "Spearman"}).rename_axis(
    "öznitelik")

# %% [markdown]
# Arı kovanı grafiği (`shap_summary.beeswarm`): en büyük ortalama |katkılı| on iki kalem, her nokta bir ilan; x katkı,
# renk özniteliğin değeri (ilanlar içindeki sırası: mavi düşük, kırmızı yüksek). Kategorik kalemler ve ad gri:
# kodlarının büyüklüğü bir şey anlatmıyor. Noktalar dikeyde rastgele yayılıyor (tohum 42); yayılma o katkıda kaç ilan
# olduğunu gösteriyor.

# %%
SEED = 42
top12 = list(fine.index[:12])
colour = pd.DataFrame({item: listings[item].rank(pct=True).to_numpy() if item in data.NUM else np.nan
                       for item in top12})
fig, ax = plt.subplots(figsize=(7.6, 5.2))
image = shap_summary.beeswarm(ax, fine_values[top12], colour, [ITEM_TR[item] for item in top12], seed=SEED)
fig.colorbar(image, ax=ax, label="öznitelik değeri (sıra)", ticks=[0, 1]).ax.set_yticklabels(["düşük", "yüksek"])
ax.set_xlabel("katkı (log); sağ tahmini yukarı iter")
ax.set_title("Her nokta bir ilan: kalemin katkısı ve değeri (kat dışı)", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Ne görüyoruz.** Yaş ve km arttıkça katkıları azalıyor, güç arttıkça artıyor; üçünde de sıra korelasyonu güçlü,
# yani katkı değerle büyük ölçüde tek yönlü değişiyor. Arı kovanında da aynısı: yaşta ve km'de kırmızı noktalar
# (yüksek değer) solda, mavi noktalar sağda; güçte tersine. Hasar kalemlerinde ilanların çoğu sıfırın hemen yanında,
# hasarlı ilanlar solda küçük kümeler. Adın ve segmentin katkısı iki yöne yayılıyor: hangi yöne ittiği aracın hangi
# araç modeli olduğuna bağlı.
#
# ### 4.2 Bağımlılık eğrileri
#
# Yaş, km ve güce karşı katkının fiyattaki karşılığı (e^φ − 1, %); kırmızı çizgi 20 yüzdelik dilimin medyanı, dilimin
# medyan değerine konmuş. Aynı değeri taşıyan çok ilan varsa dilimler birleşiyor (yaş tamsayı).

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
bins_used = {}
for ax, item in zip(axes, DIRECTION):
    x = listings[item].to_numpy(dtype=float)
    shown_x = x / 1e3 if item == "gb_mileage" else x
    effect = 100 * np.expm1(values[item].to_numpy())
    ax.scatter(shown_x, effect, s=3, alpha=0.08, linewidths=0, rasterized=True)
    ax.axhline(0, color="0.4", lw=0.8)
    quantile_bin = pd.qcut(pd.Series(shown_x), 20, duplicates="drop")
    ax.plot(pd.Series(shown_x).groupby(quantile_bin, observed=True).median(),
            pd.Series(effect).groupby(quantile_bin, observed=True).median(), color="tab:red", lw=1.6)
    bins_used[item] = quantile_bin.cat.categories.size
    ax.set_xlabel({"vehicle_age": "yaş (yıl)", "gb_mileage": "km (bin)", "power_hp_val": "güç (hp)"}[item])
axes[0].set_ylabel("katkının fiyattaki karşılığı (%)")
fig.suptitle("Öznitelik değeri ve katkısı (kat dışı); dilim sayısı: "
             + ", ".join(f"{ITEM_TR[item]} {n}" for item, n in bins_used.items()), fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Yaş: en yeni ve en eski ilanlar.** 0–2 yaşındaki ve 18 yaş ve üstündeki ilanlar (sınırlar eski zincirin). İki
# grupta yaşın katkısının medyanı; iki medyanın farkının çarpanı (tahmin modelinin yalnız yaşa yazdığı fark); iki
# grubun medyan ilan fiyatının ve medyan kat dışı tahmininin oranı.

# %%
AGE_YOUNG, AGE_OLD = (0, 3), (18, 100)
age = listings["vehicle_age"].to_numpy(dtype=float)
young, old = (age >= AGE_YOUNG[0]) & (age < AGE_YOUNG[1]), (age >= AGE_OLD[0]) & (age < AGE_OLD[1])
age_s = values["vehicle_age"].to_numpy()
pred_price = oof["pred_price"].to_numpy()
age_ends = pd.Series({"young_n": young.sum(), "old_n": old.sum(), "young_median": np.median(age_s[young]),
                      "old_median": np.median(age_s[old])})
age_ends["age_ratio"] = np.exp(age_ends["young_median"] - age_ends["old_median"])
age_ends["price_ratio"] = np.median(price[young]) / np.median(price[old])
age_ends["pred_ratio"] = np.median(pred_price[young]) / np.median(pred_price[old])

age_ends.round(4).rename({"young_n": "0–2 yaş: ilan", "old_n": "18 yaş ve üstü: ilan",
                          "young_median": "0–2 yaş: yaşın katkısının medyanı (log)",
                          "old_median": "18 yaş ve üstü: yaşın katkısının medyanı (log)",
                          "age_ratio": "yaşa yazılan farkın çarpanı", "price_ratio": "medyan ilan fiyatlarının oranı",
                          "pred_ratio": "medyan tahminlerin oranı"}).to_frame("değer")

# %% [markdown]
# Yaşa yazılan fark tahminler arasındaki farkın yalnız bir kısmı. Kalanı nereye yazılıyor? İki grubun ortalama log
# tahmini arasındaki fark, grupların ortalama katkılarının farkının toplamına tam eşit (taban değerlerin farkı da bir
# satır):

# %%
group_values = shap_summary.group_sums(values, GROUPS)
gap = group_values[young].mean() - group_values[old].mean()
gap["base"] = explained["base"][young].mean() - explained["base"][old].mean()
gap = gap.sort_values(ascending=False, kind="stable")
pred_gap = explained["pred_log"][young].mean() - explained["pred_log"][old].mean()
print(f"Ortalama log tahminlerin farkı: {pred_gap:.4f} | grupların farklarının toplamı: {gap.sum():.4f}")

gap.to_frame("gap").assign(factor=np.exp(gap), share=100 * gap / pred_gap).round(4).rename(
    index={**GROUP_TR, "base": "taban değer"}, columns={"gap": "ortalama katkı farkı (log)", "factor": "çarpan",
                                                       "share": "farkın payı (%)"}).rename_axis("0–2 yaş − 18+ yaş")

# %% [markdown]
# **Güç bantları.** Gücün katkısının medyanı dört bantta (sınırlar eski zincirin); son satırın yukarısında en üst bant
# ile en alt bant arasındaki farkın çarpanı. Gücü boş ilanlar dışarıda.

# %%
HP_BANDS = [(0, 150), (150, 200), (200, 250), (250, np.inf)]
power = listings["power_hp_val"].to_numpy(dtype=float)
power_s = values["power_hp_val"].to_numpy()
hp_bands = pd.DataFrame({(f"{low:g}–{high:g}" if np.isfinite(high) else f"{low:g} ve üstü"): {
    "n": ((power >= low) & (power < high)).sum(), "median": np.median(power_s[(power >= low) & (power < high)])}
    for low, high in HP_BANDS}).T
hp_bands["factor"] = np.exp(hp_bands["median"])
hp_ratio = np.exp(hp_bands["median"].iloc[-1] - hp_bands["median"].iloc[0])
print(f"En üst bant / en alt bant: ×{hp_ratio:.3f}")

hp_bands.round(4).astype({"n": int}).rename(columns={"n": "ilan", "median": "gücün katkısının medyanı (log)",
                                                     "factor": "çarpan"}).rename_axis("güç (hp)")

# %% [markdown]
# **Km pencereleri.** Dört km penceresinde km'nin katkısının medyanı (pencereler eski zincirin); ardışık iki pencere
# arasında tahmin modelinin km'ye yazdığı düşüş, iki pencerenin medyan km'si arasındaki her 100 bin km için
# (`shap_summary.window_steps`). Pencereler eşit aralıklı değil, bu yüzden 100 bin km'ye oranlanıyor.

# %%
KM_WINDOWS = [(0, 50_000), (100_000, 150_000), (200_000, 250_000), (350_000, np.inf)]
mileage = listings["gb_mileage"].to_numpy(dtype=float)
km_windows, km_steps = shap_summary.window_steps(mileage, values["gb_mileage"], KM_WINDOWS)
WINDOW_TR = [f"{low / 1e3:g}–{high / 1e3:g} bin" if np.isfinite(high) else f"{low / 1e3:g} bin ve üstü"
             for low, high in KM_WINDOWS]

display(km_windows.set_axis(WINDOW_TR).round(4).astype({"n": int}).rename(columns={
    "n": "ilan", "centre": "medyan km", "median": "km'nin katkısının medyanı (log)"}).rename_axis("pencere"))
km_steps.round(2).astype({"from": int, "to": int}).rename(columns={
    "from": "medyan km'den", "to": "medyan km'ye", "drop_per_100k": "100 bin km başına düşüş (%)"})

# %% [markdown]
# **Ne görüyoruz.** Yaşın katkısı en yeni araçlardan en eskilere düzenli düşüyor, km'ninki km ile düzgün düşüyor.
# Gücün katkısı güçle artıyor ama düzgün değil: noktalar belli güç değerlerinde kümeleniyor ve medyan çizgisi bir yerde
# kısa bir süre geri iniyor. 0–2 yaş ile 18 yaş ve üstü arasındaki tahmin farkının büyük
# kısmını tahmin modeli yaşa yazıyor; kalanın çoğunu km'ye, sonra motora ve hasara: iki grup bu kalemlerde de ayrılıyor.
# İki grubun medyan tahminlerinin oranı medyan ilan fiyatlarının oranına çok yakın. Gücün katkısının medyanı her bantta
# bir öncekinden büyük. Km pencerelerinde tahmin modelinin km'ye yazdığı düşüş ortadaki adımda en büyük, en yüksek km'de
# en küçük. Bu sayılar yaşın ya da km'nin "fiyattaki bedeli" diye okunmamalı: yaş ile km birlikte değişiyor, ve aynı
# doğrulukta başka bir tahmin modeli payı ikisi arasında başka türlü bölüyor (5.4). Güç de bilgisini araç modelinin
# adıyla ve hacimle paylaşıyor (3. defter, 4.1).
#
# ### 4.3 İki grup
#
# Hangi tek bölme ilanları katkılarına göre en iyi ikiye ayırır? Tek bölmeli bir karar ağacı (`DecisionTreeRegressor`,
# iki yaprak, tohum 42) öznitelik değerlerinden bütün kalemlerin katkılarını birlikte tahmin ediyor; seçtiği bölme
# veriden geliyor, biz vermiyoruz. shap kütüphanesinin `cohorts` yöntemi de aynı şeyi yapar. Girdi yalnız sayısal
# öznitelikler: kategorik kodların büyüklüğü bir şey anlatmıyor. Tabloda 3.1'in en büyük on iki kalemi, iki grupta
# ortalama |katkıları|.

# %%
splitter = DecisionTreeRegressor(max_leaf_nodes=2, random_state=SEED).fit(listings[data.NUM], fine_values)
split_item, threshold = data.NUM[splitter.tree_.feature[0]], float(splitter.tree_.threshold[0])
left = splitter.apply(listings[data.NUM]) == splitter.tree_.children_left[0]       # ağacın kendi ayırdığı gibi
print(f"Bölme: {ITEM_TR[split_item]} ≤ {threshold:g} ({int(left.sum())} ilan) ve > {threshold:g} "
      f"({int((~left).sum())} ilan)")

cohort_abs = pd.DataFrame({"left": np.abs(fine_values[left]).mean(), "right": np.abs(fine_values[~left]).mean()}
                          ).loc[top12]
cohort_abs.round(4).rename(index=ITEM_TR, columns={"left": f"{ITEM_TR[split_item]} ≤ {threshold:g}",
                                                   "right": f"{ITEM_TR[split_item]} > {threshold:g}"}
                           ).rename_axis("ortalama |katkı|")

# %% [markdown]
# |katkı| ortalama bir ilana göre farkı ölçer: yaşı ilanların ortasına yakın bir aracın yaş katkısı küçüktür. Yaşın
# ortalama |katkısı| yaş bantlarında:

# %%
AGE_BANDS = [(0, 5), (5, 9), (9, 13), (13, 17), (17, 100)]
age_abs = pd.DataFrame({(f"{low}–{high - 1}" if high < 100 else f"{low}+"): {
    "n": ((age >= low) & (age < high)).sum(), "mean_abs": np.abs(age_s[(age >= low) & (age < high)]).mean()}
    for low, high in AGE_BANDS}).T
age_abs.round(4).astype({"n": int}).rename(columns={"n": "ilan", "mean_abs": "yaşın ortalama |katkısı|"}).rename_axis(
    "yaş")

# %% [markdown]
# **Ne görüyoruz.** Bölmeyi yaş veriyor. Yaşın ortalama |katkısı| genç grupta yaşlı gruptakinden büyük; bunu "tahmin
# modeli yeni araçta yaşa daha çok bakıyor" diye okumak yanıltır. Yaş bantlarında ortalama |katkı| V biçiminde:
# ilanların ortasındaki yaşlarda en küçük, en yeni ve en eski araçlarda en büyük. İki grup V'nin iki kolunu ve
# çukurunu farklı oranlarda içerdiği için ortalamaları farklı. Öteki kalemlerde iki grubun farkı daha küçük.
#
# ### 4.4 Yaş ve km birlikte
#
# Km'ye karşı km'nin katkısı, renk ilanın yaşı. Altında aynı 150–250 bin km bandında km'nin katkısının medyanı, 10
# yaşın altındaki ve 10 yaş ve üstündeki ilanlarda (sınırlar eski zincirin).

# %%
fig, ax = plt.subplots(figsize=(7, 4))
image = ax.scatter(mileage / 1e3, values["gb_mileage"], c=age, s=3, cmap="viridis", alpha=0.5, linewidths=0,
                   rasterized=True)
fig.colorbar(image, ax=ax, label="yaş (yıl)")
ax.axhline(0, color="0.4", lw=0.8)
ax.set(xlabel="km (bin)", ylabel="km'nin katkısı (log)")
ax.set_title("Aynı km, farklı yaş: km'nin katkısı (kat dışı)", fontsize=10)
fig.tight_layout()
plt.show()

KM_BAND, AGE_SPLIT = (150_000, 250_000), 10


def km_by_age(km_values):
    """150-250 bin km bandında km'nin katkısının medyanı ve ilan sayısı, 10 yaşın altında ve 10 yaş ve üstünde."""
    band = (mileage >= KM_BAND[0]) & (mileage < KM_BAND[1])
    km_values = np.asarray(km_values, dtype=float)
    return pd.Series({"young_n": (band & (age < AGE_SPLIT)).sum(), "old_n": (band & (age >= AGE_SPLIT)).sum(),
                      "young": np.median(km_values[band & (age < AGE_SPLIT)]),
                      "old": np.median(km_values[band & (age >= AGE_SPLIT)])})


km_age = km_by_age(values["gb_mileage"])
km_age.round(4).rename({"young_n": "10 yaş altı: ilan", "old_n": "10 yaş ve üstü: ilan",
                        "young": "10 yaş altı: km'nin katkısının medyanı (log)",
                        "old": "10 yaş ve üstü: km'nin katkısının medyanı (log)"}).to_frame("150–250 bin km")

# %% [markdown]
# **Ne görüyoruz.** Aynı km'de yaşlı araçların noktaları gençlerinkinin üstünde: bu tahmin modeli aynı km'de yaşlı
# araçta km'ye daha küçük bir düşüş yazıyor; bantta km'nin katkısının medyanı 10 yaşın altında daha eksi. Bunu "yaşlı
# araçta km fiyatı daha az düşürür" diye okumak yanlış olur: aynı km'deki genç araç, yaşına göre çok km yapmış bir araç,
# ve bu farkı yaşa mı km'ye mi yazacağını tahmin modeli seçiyor. Aynı karşılaştırma CatBoost'ta ters yönde çıkıyor
# (5.4).

# %% [markdown]
# ## 5. Üç tahmin modeli
#
# **Soru.** 3. defterde (2.5) iki CatBoost tahmin modeli LightGBM'e yakın doğrulukta çıkmıştı. Aynı doğrulukta tahmin
# modelleri payları aynı biçimde mi bölüyor?
#
# ### 5.1 Üç son tahmin modeli
#
# Üç tahmin modeli bütün ilanlarla eğitiliyor ve bütün ilanlarda açıklanıyor:
#
# - **LightGBM**: 3. defterin son tahmin modeli, yani servis edilen tahmin modeli (`model.fit_final`; önbellekten).
#   `shap_tools.final_lightgbm_shap` onu son tahmin modelinin matrisinde açıklar.
# - **CatBoost, aynı matrislerde** (`shap_tools.final_catboost_shap`): aynı matris, kategorikler CatBoost'a kategorik
#   olarak bildiriliyor.
# - **CatBoost, kendi metin işleyişiyle** (`shap_tools.final_catboost_native_shap`): ham öznitelikler; araç modeli ve
#   seri adı metin özniteliği, birer kolon.
#
# İki CatBoost 3. defterin ayarlarıyla (`model.CB_PARAMS`) eğitiliyor; burada yalnız açıklanmak için, hiçbir dosyaya
# yazılmıyor. Katkıları CatBoost'un kendi SHAP'i (`ShapValues`), tek iş parçacığında. Üçü de son tahmin modeli olduğu
# için karşılaştırma eşit koşulda: CatBoost'un kat modelleri saklanmıyor (`model.oof_catboost` yalnız tahminleri
# döndürüyor), kat dışı SHAP'leri bu defterde yok. Tabloda üçünün 3. defterdeki kat dışı MAPE'si (önbellekteki
# kayıtlardan), taban değerleri ve taban değer + katkılar ile tahmin arasındaki en büyük fark. Önbellekten:

# %%
final_trees = int(np.median(cache.load_or_run(model.oof_lightgbm, model_table, cv_folds)["trees"]))
variants = {"lightgbm": cache.load_or_run(shap_tools.final_lightgbm_shap, model_table, final_trees),
            "catboost": cache.load_or_run(shap_tools.final_catboost_shap, model_table),
            "catboost_native": cache.load_or_run(shap_tools.final_catboost_native_shap, model_table)}
VARIANT_TR = {"oof": "LightGBM, kat dışı (3. bölüm)", "lightgbm": "LightGBM (son tahmin modeli)",
              "catboost": "CatBoost, aynı matrislerde", "catboost_native": "CatBoost, kendi metin işleyişiyle"}

oof_mape = {"lightgbm": model.price_metrics(price, oof["pred_price"])["mape"],
            "catboost": model.price_metrics(price, np.expm1(cache.load_or_run(
                model.oof_catboost, model_table, cv_folds)))["mape"],
            "catboost_native": model.price_metrics(price, np.expm1(cache.load_or_run(
                model.oof_catboost_native, model_table, cv_folds)))["mape"]}
pd.DataFrame({"mape": pd.Series(oof_mape).round(2),
              "base": {name: round(run["base"], 4) for name, run in variants.items()},
              "additivity": {name: f"{run['additivity']:.1e}" for name, run in variants.items()}}).rename(
    index=VARIANT_TR, columns={"mape": "kat dışı MAPE (%, 3. defter)", "base": "taban değer (log)",
                               "additivity": "taban + katkılar − tahmin, en büyük"}).rename_axis("tahmin modeli")

# %% [markdown]
# **Ne görüyoruz.** Üç tahmin modelinin kat dışı doğruluğu birbirine yakın. Üçünde de taban değer ile katkıların
# toplamı tahmini kayan nokta hassasiyetinde veriyor; taban değerler de birbirine çok yakın.
#
# ### 5.2 Katkı kendi kolonunu izliyor mu
#
# Paylar karşılaştırılmadan önce bir soru: her kalemin katkısı gerçekten o kalemin mi? Katkı ağırlıkla kalemin kendi
# değerine bağlı olmalı: aynı kaput durumundaki ilanlarda kaput kaleminin katkıları birbirine yakın, farklı
# durumlarda farklı olmalı. Ölçü (`shap_summary.own_share`): katkının ilanlar arasındaki varyansının, kalemin kendi
# kolonunun değerlerine göre gruplanınca grup ortalamalarıyla açıklanan payı (sayısal kolonlar 20 dilimde). 1'e yakın:
# katkı kendi kolonunu izliyor; 0'a yakın: izlemiyor. Etkileşimler yüzünden 1 olmak zorunda değil; markada katkı zaten
# sıfıra yakın. Araç modeli adı burada sınanamıyor: yüzlerce değeri var ve öteki kategoriklerin çoğunu belirliyor.

# %%
OWN_ITEMS = [item for item in data.CAT + data.TEXT + data.NUM if item != "model"]
runs = {"oof": explained, **variants}
own = pd.DataFrame({name: {item: shap_summary.own_share(run["values"][item], listings[item]) for item in OWN_ITEMS}
                    for name, run in runs.items()})
native_series = pd.Series({column: shap_summary.own_share(variants["catboost_native"]["values"]["series"],
                                                          listings[column]) for column in data.CAT + ["series"]})
print(f"Kendi metin işleyişli CatBoost'ta 'seri adı' kaleminin katkısını en çok açıklayan kolon: "
      f"{ITEM_TR[native_series.idxmax()]} ({native_series.max():.2f})")

own.round(2).rename(index=ITEM_TR, columns=VARIANT_TR).rename_axis("kendi kolonunun açıkladığı pay")

# %% [markdown]
# **Ne görüyoruz.** İki LightGBM'de ve aynı matrisli CatBoost'ta kalemlerin çoğunun katkısı büyük ölçüde kendi
# kolonuna göre ayrılıyor; düşük kalanlar katkısı çok küçük kalemler (marka, çekiş, tampon kalemleri) ve bilgisini
# başka kalemlerle paylaşan hacim. Kendi metin işleyişli CatBoost'ta sayısal kalemler de öteki tahmin modellerindeki
# gibi; ama kategorik kalemlerin hiçbiri kendi kolonunu izlemiyor, ve "seri adı" diye etiketlenen katkıyı en çok kaput
# durumunun değerleri açıklıyor. Bu tahmin modelinin SHAP çıktısında kategorik ve metin kolonlarının katkıları kendi
# kolonlarının adını taşımıyor. Aynı eğitim ayrı süreçlerde tekrarlanınca bu kalemlerin dağılımı iki ayrı biçim alıyor,
# tahminler bit bit aynı kalırken (depo dışında ölçüldü; `docs/notebook-weaknesses.md`). Bu yüzden kendi metin
# işleyişli CatBoost'tan aşağıda yalnız sayısal kalemler kullanılıyor: yaş, km ve motor.
#
# ### 5.3 Paylar
#
# 3.2'deki gruplar ve kural; ilk kolon 3. bölümün kat dışı payları.

# %%
variant_groups = {name: group_table(run["values"]) for name, run in runs.items() if name != "catboost_native"}
variant_share = pd.DataFrame({name: table["share"] for name, table in variant_groups.items()}).loc[groups.index]
variant_value = pd.DataFrame({name: table["value"] for name, table in variant_groups.items()}).loc[groups.index]
final_gap = (variant_share["lightgbm"] - variant_share["oof"]).abs()
print(f"Son tahmin modeli ile kat dışı arasında en büyük pay farkı: {final_gap.max():.2f} puan "
      f"({GROUP_TR[final_gap.idxmax()]})")

variant_share.round(1).rename(index=GROUP_TR, columns=VARIANT_TR).rename_axis("grup (pay, %)")

# %%
fig, ax = plt.subplots(figsize=(8.4, 3.8))
shown_groups = list(groups.index[:6])
positions = np.arange(len(shown_groups))
for i, name in enumerate(["oof", "lightgbm", "catboost"]):
    ax.bar(positions + (i - 1) * 0.27, variant_share.loc[shown_groups, name], width=0.27, label=VARIANT_TR[name])
ax.set_xticks(positions, [GROUP_TR[g] for g in shown_groups], rotation=20, ha="right")
ax.set_ylabel("pay (%)")
ax.set_title("Grupların payı: iki LightGBM ve aynı matrisli CatBoost (en büyük altı grup)", fontsize=10)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Ne görüyoruz.** Son tahmin modelinin payları kat dışı paylara çok yakın: bütün ilanlarla eğitilmek tahmin
# modelinin neye dayandığını pek değiştirmiyor; en büyük fark adda. CatBoost ise payları belirgin başka bölüyor: yaşa
# daha az, km'ye ve ada daha çok. İlk üç grup iki tahmin modelinde de yaş, motor ve km; sıraları farklı. Marka iki
# tahmin modelinde de sıfıra yakın.
#
# ### 5.4 Yaş ile km: toplam yakın, bölüşüm tahmin modeline bağlı
#
# Üç tahmin modeli aynı ilanları açıklıyor. Her ilanda yaşın katkısı, km'nin katkısı ve ikisinin toplamı son LightGBM
# ile iki CatBoost arasında ne kadar örtüşüyor (ilan başına korelasyon)? Altında her tahmin modelinde yaşın, km'nin ve
# ikisinin toplamının ortalama |katkısı|, 4.2'deki km pencerelerinin ilk adımı ve 4.4'teki aynı km bandında yaşa göre
# km katkısı.

# %%
lgb_values = variants["lightgbm"]["values"]
agreement = {}
for name in ["catboost", "catboost_native"]:
    other = variants[name]["values"]
    agreement[name] = {
        "age": np.corrcoef(lgb_values["vehicle_age"], other["vehicle_age"])[0, 1],
        "mileage": np.corrcoef(lgb_values["gb_mileage"], other["gb_mileage"])[0, 1],
        "age_mileage": np.corrcoef(lgb_values["vehicle_age"] + lgb_values["gb_mileage"],
                                   other["vehicle_age"] + other["gb_mileage"])[0, 1]}
agreement = pd.DataFrame(agreement).T

agreement.round(4).rename(index=VARIANT_TR, columns={"age": "yaş", "mileage": "km", "age_mileage": "yaş + km"}
                          ).rename_axis("son LightGBM ile, ilan başına korelasyon")

# %%
split_table = {}
for name, run in runs.items():
    age_c, km_c = run["values"]["vehicle_age"], run["values"]["gb_mileage"]
    _, steps = shap_summary.window_steps(mileage, km_c, KM_WINDOWS)
    by_age = km_by_age(km_c)
    split_table[name] = {"age": np.abs(age_c).mean(), "mileage": np.abs(km_c).mean(),
                         "age_mileage": np.abs(age_c + km_c).mean(),
                         "engine": np.abs(run["values"][GROUPS["engine"]].sum(axis=1)).mean(),
                         "km_step": steps["drop_per_100k"].iloc[0], "km_young": by_age["young"],
                         "km_old": by_age["old"]}
split_table = pd.DataFrame(split_table).T

split_table.round(4).rename(index=VARIANT_TR, columns={
    "age": "yaş: ortalama |katkı|", "mileage": "km: ortalama |katkı|", "age_mileage": "yaş + km: ortalama |katkı|",
    "engine": "motor: ortalama |katkı|", "km_step": "ilk km adımı: 100 bin km başına düşüş (%)",
    "km_young": "150–250 bin km, 10 yaş altı: km katkısı", "km_old": "150–250 bin km, 10 yaş ve üstü: km katkısı"}
).rename_axis("tahmin modeli")

# %% [markdown]
# **Ne görüyoruz.** Yaşın ve km'nin ayrı ayrı katkıları tahmin modelinden tahmin modeline belirgin değişiyor:
# LightGBM yaşa, iki CatBoost km'ye daha çok pay veriyor. İkisinin toplamı ise hemen hemen aynı: ilan başına
# korelasyonu ayrı ayrı katkılarınkinden yüksek, ortalama |toplamı| dört satırda birbirine yakın. İlk km adımında iki
# CatBoost'un km'ye yazdığı düşüş LightGBM'inkinin belirgin üstünde; aynı km bandında yaşa göre km katkısı
# CatBoost'larda ters yönde: genç araçta değil, yaşlı araçta daha eksi. Motorun katkısı da tahmin modeline göre
# değişiyor. Sonuç: yaş ile km'nin birlikte katkısı üç tahmin modelinin üzerinde anlaştığı bir sayı. İkisi arasındaki
# bölüşüm, km'nin "100 bin km başına bedeli" ve "yaşlı araçta km daha az düşürür" gibi okumalar tahmin modelinin
# seçimi; veriden okunmaz.
#
# ### 5.5 Adın parça sayısı
#
# 3.3'teki büyüme tahmin modelleri arasında karşılaştırmayı da bozar. Her tahmin modelinde adın işaretli toplamı ve
# 170 SVD kolonunun ayrı ayrı toplamı:

# %%
name_pieces = {}
for name, run in runs.items():
    if name == "catboost_native":
        continue
    columns = [column for column in run["abs_mean"].index if column.startswith(("model_", "series_"))]
    name_pieces[name] = {"columns": len(columns), "signed": variant_value.loc["model_series", name],
                         "columns_sum": run["abs_mean"][columns].sum()}
name_pieces = pd.DataFrame(name_pieces).T
name_pieces["ratio"] = name_pieces["columns_sum"] / name_pieces["signed"]

name_pieces.round(4).astype({"columns": int}).rename(index=VARIANT_TR, columns={
    "columns": "adın kolonu", "signed": "işaretli toplam", "columns_sum": "kolonların ayrı toplamı",
    "ratio": "oran"}).rename_axis("tahmin modeli")

# %% [markdown]
# **Ne görüyoruz.** Üç satırda da adın kolonları ayrı ayrı toplanınca işaretli toplamın iki katını aşıyor ve
# kat sayısı tahmin modeline göre değişiyor. Adı daha az kolonla gören bir tahmin modeli (kendi metin işleyişli
# CatBoost adı iki kolonla görüyor) ayrı toplamda bu kadar büyümezdi; ayrı toplamla tahmin modellerini karşılaştırmak,
# girdilerinin nasıl bölündüğünü karşılaştırmak olurdu.

# %% [markdown]
# ## Özet
#
# - **Kat dışı SHAP (1):** her ilanı onu görmemiş kat modeli açıklıyor. Yeniden kurulan kat modelleri temel koşumun
#   tahminlerini bit bit veriyor; taban değer + katkılar her ilanda tahmini veriyor.
# - **Bir ilanın tahmini (2):** tipik büyüklükte hata yapılan bir ilanda tahmin, taban değerden kalemlerin çarpanlarıyla
#   kuruluyor. İlanların ortasına yakın bir özniteliğin katkısı küçük. Tahminle ilan fiyatı arasındaki fark dökümde yok.
# - **Neye dayanıyor (3):** yaş, motor, km ve ad payın büyük kısmını alıyor; marka sıfıra yakın, çünkü bilgisi araç
#   modelinin adında. Grubun katkısı işaretli toplam; üyeleri ayrı ayrı toplamak girdinin bölünüşüne göre büyür. Payları
#   yakın grupların sırası kattan kata oynuyor.
# - **Yön ve biçim (4):** yaş ve km arttıkça katkı azalıyor, güç arttıkça artıyor; yaşın ve km'nin eğrisi düzgün,
#   gücünki basamaklı. |katkı| ortalama bir ilandan uzaklığı ölçer: yaşınki V biçiminde.
# - **Üç tahmin modeli (5):** aynı doğrulukta tahmin modelleri payları farklı bölüyor; yaş ile km'nin toplamı yakın,
#   aralarındaki bölüşüm değil. Kendi metin işleyişli CatBoost'un kategorik ve metin katkıları kendi kolonlarını
#   izlemiyor; ondan yalnız sayısal kalemler kullanıldı.
#
# **Bu sayılar nasıl okunmalı.** SHAP tahmin modelinin ne yaptığını anlatır, fiyatın neden öyle olduğunu değil; öteki
# öznitelikler sabitken bir özniteliğin fiyatla ilişkisi 2. defterin hedonik regresyonunda. Birlikte değişen
# özniteliklerin payları (yaş ile km, ad ile segment, güç ile ad) tahmin modelinin bölüşümü; yalnız toplamları tahmin
# modelinden bağımsız gibi duruyor. Katkılar log ölçekte, fiyatta çarpan olarak okunur. Ağaç yolu kipinde bir
# özniteliğin "bilinmemesi" eğitim ilanlarının dağılımıyla tanımlı; başka bir tanım (ör. ayrı bir arka plan verisiyle)
# başka paylar verirdi.

# %% [markdown]
# ## Başlık sayıları
#
# Defterin sayıları tek tabloda, her biri hesaplandığı bölümle. Tablo iki iş görüyor: sonuçları bir arada gösteriyor ve
# defter yeniden çalıştırıldığında sayıların değişip değişmediği bu tablodan denetleniyor; bu yüzden kısa tutulmadı.
# Anahtarlar kod adı olduğu için İngilizce; sayılar yukarıdaki tablolardaki gibi yuvarlandı. Kendi metin işleyişli
# CatBoost'un sayıları tabloda yok: atıfları koşumdan koşuma iki biçim arasında gidip geliyor (5.2).

# %%
rows = [
    ("shap_listings", int(len(values)), "kat dışı açıklanan ilan", "1.2"),
    ("example_abs_resid_pct", float(round(abs_resid[chosen], 2)), "örnek ilan: |artık| (%)", "2"),
    ("example_pred_price", int(round(np.expm1(row_pred))), "örnek ilan: kat dışı tahmin (₺)", "2"),
    ("example_top_items", " ".join(order[:3]), "örnek ilan: en büyük üç kalem", "2"),
    ("example_contribution_sum", float(round(row_values.sum(), 4)), "örnek ilan: katkıların toplamı (log)", "2"),
    ("share_vehicle_age_pct", float(round(fine.loc["vehicle_age", "share"], 1)), "kalem payı: yaş (%)", "3.1"),
    ("share_power_pct", float(round(fine.loc["power_hp_val", "share"], 1)), "kalem payı: güç (%)", "3.1"),
    ("share_mileage_pct", float(round(fine.loc["gb_mileage", "share"], 1)), "kalem payı: km (%)", "3.1"),
    ("share_model_series_pct", float(round(fine.loc["model_series", "share"], 1)), "kalem payı: ad (%)", "3.1"),
    ("group_share_engine_pct", float(round(groups.loc["engine", "share"], 1)), "grup payı: motor (%)", "3.2"),
    ("group_share_damage_pct", float(round(groups.loc["damage", "share"], 1)), "grup payı: hasar (%)", "3.2"),
    ("group_share_segment_pct", float(round(groups.loc["segment", "share"], 1)), "grup payı: segment (%)", "3.2"),
    ("typical_age_pct", float(round(groups.loc["vehicle_age", "typical"], 2)), "yaş: fiyatta tipik etki (%)", "3.2"),
    ("typical_engine_pct", float(round(groups.loc["engine", "typical"], 2)), "motor: fiyatta tipik etki (%)", "3.2"),
    ("age_mileage_share_pct", float(round(joint.loc["age_mileage", "share"], 1)), "yaş + km birlikte: pay (%)", "3.2"),
    ("name_columns_ratio", float(round(pieces.loc["model_series", "ratio"], 4)),
     "ad: 170 kolonun ayrı toplamı / işaretli toplam", "3.3"),
    ("damage_columns_ratio", float(round(pieces.loc["damage", "ratio"], 4)),
     "hasar: 13 kolonun ayrı toplamı / işaretli toplam", "3.3"),
    ("folds_same_order", same_order, "grup sırası bütün ilanlardakiyle aynı olan kat", "3.4"),
    ("brand_mean_abs", float(round(groups.loc["brand", "value"], 5)), "marka: ortalama |katkı|", "3.5"),
    ("spearman_age", float(round(direction.loc["vehicle_age", "rho"], 4)), "yaş ile katkısı: Spearman", "4.1"),
    ("spearman_mileage", float(round(direction.loc["gb_mileage", "rho"], 4)), "km ile katkısı: Spearman", "4.1"),
    ("spearman_power", float(round(direction.loc["power_hp_val", "rho"], 4)), "güç ile katkısı: Spearman", "4.1"),
    ("age_ends_age_ratio", float(round(age_ends["age_ratio"], 4)), "0–2 / 18+ yaş: yaşa yazılan farkın çarpanı",
     "4.2"),
    ("age_ends_pred_ratio", float(round(age_ends["pred_ratio"], 4)), "0–2 / 18+ yaş: medyan tahminlerin oranı", "4.2"),
    ("age_ends_age_gap_pct", float(round(100 * gap["vehicle_age"] / pred_gap, 2)),
     "0–2 / 18+ yaş: tahmin farkının yaşa yazılan payı (%)", "4.2"),
    ("hp_band_ratio", float(round(hp_ratio, 4)), "güç: en üst bant / en alt bant çarpanı", "4.2"),
    ("km_first_step_pct", float(round(km_steps["drop_per_100k"].iloc[0], 2)),
     "km: ilk adımda 100 bin km başına düşüş (%)", "4.2"),
    ("cohort_split", f"{split_item} <= {threshold:g}", "iki grubun bölmesi", "4.3"),
    ("cohort_age_mean_abs_left", float(round(cohort_abs.loc["vehicle_age", "left"], 4)),
     "yaşın ortalama |katkısı|, bölmenin genç tarafı", "4.3"),
    ("cohort_age_mean_abs_right", float(round(cohort_abs.loc["vehicle_age", "right"], 4)),
     "yaşın ortalama |katkısı|, bölmenin yaşlı tarafı", "4.3"),
    ("km_band_young_median", float(round(km_age["young"], 4)), "150–250 bin km, 10 yaş altı: km katkısı", "4.4"),
    ("km_band_old_median", float(round(km_age["old"], 4)), "150–250 bin km, 10 yaş ve üstü: km katkısı", "4.4"),
    ("final_oof_max_share_gap", float(round(final_gap.max(), 2)), "son tahmin modeli ile kat dışı: en büyük pay farkı",
     "5.3"),
    ("catboost_share_age_pct", float(round(variant_share.loc["vehicle_age", "catboost"], 1)),
     "aynı matrisli CatBoost: yaşın payı (%)", "5.3"),
    ("catboost_share_mileage_pct", float(round(variant_share.loc["gb_mileage", "catboost"], 1)),
     "aynı matrisli CatBoost: km'nin payı (%)", "5.3"),
    ("catboost_corr_age_mileage", float(round(agreement.loc["catboost", "age_mileage"], 4)),
     "son LightGBM ile CatBoost: yaş + km katkısının ilan başına korelasyonu", "5.4"),
    ("catboost_corr_mileage", float(round(agreement.loc["catboost", "mileage"], 4)),
     "son LightGBM ile CatBoost: km katkısının ilan başına korelasyonu", "5.4"),
    ("catboost_km_first_step_pct", float(round(split_table.loc["catboost", "km_step"], 2)),
     "aynı matrisli CatBoost: ilk km adımında 100 bin km başına düşüş (%)", "5.4"),
    ("catboost_name_columns_ratio", float(round(name_pieces.loc["catboost", "ratio"], 4)),
     "aynı matrisli CatBoost: adın kolon toplamı / işaretli toplam", "5.5"),
]
headline = {key: value for key, value, _, _ in rows}

headline_table = pd.DataFrame(rows, columns=["key", "value", "description", "section"], dtype=object).set_index("key")
headline_table[["value", "section", "description"]].rename_axis("anahtar").rename(
    columns={"value": "değer", "section": "bölüm", "description": "ne"})
