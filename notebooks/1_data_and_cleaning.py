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
# # 1. Veri ve temizlik
#
# **Proje.** İkinci el BMW ve Audi otomobil ilanlarının fiyatını ne belirliyor ve bir tahmin modeli bu fiyatı ne
# kadar isabetle öngörebilir? Veri bir ilan sitesinden, farklı günlerde yapılan taramalarla toplandı. Hedef ilandaki
# fiyattır, satış fiyatı değil: satış fiyatı pazarlıkla bundan ayrılır.
#
# **Bu defter.** Veri ne ve tahmin modeline girmeden önce neyi neden temizledik? Sonraki defterler burada kurulan
# ilan tablosuyla çalışır. Bu defterde tahmin modeli eğitilmez; her sayı burada, her koşumda yeniden hesaplanır.
#
# | bölüm | soru |
# |---|---|
# | Kurulum ve veri | Bir satır ne, hangi taramalar var, tahmin modeli hangi kolonları kullanıyor? |
# | 1. Tekilleştirme ve sızıntı | Satırlar ilana nasıl iniyor, toplama sınırları ne, aynı araç iki ilan olabilir mi? |
# | 2. Motor kuralı | Site gücü ve hacmi aralık olarak verdiğinde hangi tek sayı kullanılmalı? |
# | 3. Belirtilmemiş paneller | Orijinal sayılan "belirtilmemiş" hasar cevabı kaç parçada, kaç ilanda var? |
# | 4. Eksiklik | Hangi kolonlar boş, hangileri birlikte boş, her ham kolon neden alındı ya da atıldı? |
# | Başlık sayıları | Defterin sayıları, hesaplandıkları bölümle, tek tabloda |
#
# Defter hiçbir dosya yazmaz; veritabanını, ham sayfaları ve ayar dosyalarını yalnız okur. İlan numaraları (`ad_id`)
# ve satıcıların yazdığı metinler hiçbir çıktıda gösterilmez. Sonuçların sayıları metinde yazılmaz, hücre
# çıktılarında görünür; metin neye bakılacağını ve ne görüldüğünü söyler.

# %% [markdown]
# > **Terimler**
# >
# > - **araç modeli**: ilanın `model` kolonu, aracın model adı (ör. "320i Sport Line").
# > - **tahmin modeli**: ilan fiyatını tahmin eden LightGBM (3. defter).
# >
# > İki anlam karışabileceği için bu defterde "model" kelimesi tek başına kullanılmaz.
# >
# > - **tarama**: sitenin belirli bir günde baştan sona taranması.
# > - **tarama satırı**: bir ilanın bir taramadaki kaydı. Aynı ilan birden çok taramada görülebilir.
# > - **ilan**: tekil ilan, `ad_id` başına bir. Her ilan en son görüldüğü taramadaki satırıyla temsil edilir.
# > - **öznitelik**: tahmin modelinin girdisi olan kolon.
# > - **model yılı**: aracın model yılı (`gb_year`).

# %% [markdown]
# ## Kurulum ve veri
#
# İlk hücre kütüphaneleri ve defterin yanındaki `lib` klasöründen üç modülü yükler: `data` (veriyi okuma ve
# türetilen kolonlar), `cleaning` (plaka türü ve ham hasar listeleri) ve `missing` (birlikte boş bloklar ve kb/gb
# ikizleri). Modüller dosya yollarını kendi konumlarından bulur.

# %%
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lib import cleaning, data, missing

pd.set_option("display.max_colwidth", None)   # uzun kolon listeleri tablolarda kesilmesin

# %% [markdown]
# ### Veri
#
# Veri `data/cars.duckdb` dosyasındaki `car_listings` tablosunda: her satır bir ilanın bir taramadaki kaydı. Tablo,
# toplanan ham sayfalardan `db/` klasöründeki kodla kurulur. Değerler sitede göründüğü gibi bırakılır; boş olan boş
# kalır.
#
# `data.load_rows` bu tablodan fiyatı 0'dan büyük ve plakası TR olan (`gb_plate_origin = '(TR) Türkiye'`) satırları
# okur. `latest_only=False` bu satırların hepsini verir; varsayılan hâli her `ad_id` için yalnız en son taramadaki
# satırı tutar, yani ilan başına bir satır verir. İki durumda da satırlar `ad_id` sırasındadır.

# %%
all_rows_raw = data.load_rows(latest_only=False)   # bütün TR plakalı tarama satırları
raw_listings = data.load_rows()                     # ilan başına en son satır
print("Tarama satırları (satır, kolon):", all_rows_raw.shape)
print("İlanlar (satır, kolon):", raw_listings.shape)

# %% [markdown]
# `data.add_features` ham satırlara tahmin modelinin kullandığı kolonları ekler ve yeni bir tablo döndürür:
#
# - `vehicle_age`: yaş, yani tarama yılı eksi model yılı; en az 0.
# - `power_hp_val` ve `engine_cc_val`: motor gücü ve hacmi tek sayı olarak. Site bunları bazı ilanlarda aralık
#   olarak verir. Güç için iki sınırın ortalaması, hacim için üst sınır alınır; kesin değerde iki sınır aynıdır.
#   Veritabanında da bu adlarla kolon var; fonksiyon onların üstüne yazar. Kuralın gerekçesi 2. bölümde.
# - `is_heavy_damaged`: ağır hasar kaydı. Sayfa bilgi vermemişse 0, yani ağır hasarsız sayılır.
# - `segment`: aracın sınıfı (B, C, D, E, F; S spor araç). Seriden gelir: 3 Serisi ve A4 D, 5 Serisi ve A6 E gibi.
#   Tek bir sınıfa düşmeyen performans aileleri (M, S, RS) araç modeli adındaki rakamdan çözülür: M3, 3 Serisi gibi
#   D olur. i8 ve Z4 M spor araç sayılır. Çözülemeyen bir seri kalırsa fonksiyon durur.
# - Hasar: site 13 kaporta parçasının her biri için bir cevap verir; veritabanında her parçanın üç bayrağı var
#   (değişen, boyalı, lokal boyalı). Tek parça olan tavan, kaput ve bagaj için birer **durum** kolonu türetilir
#   (`roof_state`, `hood_state`, `trunk_state`; öncelik sırası değişen, boyalı, lokal, orijinal). Kapı (4 parça),
#   çamurluk (4) ve tampon (2) grupları için **sayı** kolonları türetilir: gruptaki kaç parça değişen, kaç parça
#   boyalı, kaç parça lokal boyalı (ör. `door_painted`, boyalı kapı sayısı). Boş bayrak 0 sayılır.
# - `snap`: taramanın tarihi, metin olarak.
#
# Metin ve kategorik özniteliklerde boş değer `"missing"` adlı ayrı bir kategori olur. Sayısal özniteliklerde boş
# değer boş kalır; tahmin modeli boşluğu kendisi işler.

# %%
all_rows = data.add_features(all_rows_raw)
listings = data.add_features(raw_listings)

added = [column for column in listings.columns if column not in raw_listings.columns]
print(len(added), "yeni kolon:", ", ".join(added))

# %% [markdown]
# Hangi taramalar var ve her birinde kaç satır? İkinci kolon, en son o taramada görülen ilan sayısı: her ilan son
# görüldüğü taramanın satırıyla temsil edildiği için ilanlar taramalara böyle dağılıyor.

# %%
snapshot_table = pd.DataFrame({"rows": all_rows["snap"].value_counts(),
                               "listings_last_seen": listings["snap"].value_counts()}).sort_index()

snapshot_table.rename_axis("tarama").rename(columns={"rows": "tarama satırı",
                                                     "listings_last_seen": "en son bu taramada görülen ilan"})

# %% [markdown]
# **Ne görüyoruz.** Her taramada benzer sayıda satır var. Son taramanın bütün satırları kendi ilanı, çünkü ondan
# sonra tarama yok. İlk taramada ise satırların çoğu ilanın son görüldüğü yer değil: o ilanlar sonraki taramalarda
# yeniden görülmüş. Satırdan ilana bu iniş 1. bölümde ayrıntılı.
#
# Marka başına ilan:

# %%
listings["brand"].value_counts().rename_axis("marka").rename("ilan").to_frame()

# %% [markdown]
# ### Tahmin modelinin kolonları
#
# `data.FEATURES` tahmin modelinin kullandığı kolonların listesi. Üç parçadan oluşur: `data.TEXT` (metin olarak
# işlenen adlar), `data.CAT` (kategorik kolonlar) ve `data.NUM` (sayısal kolonlar). Kolon adlarındaki `kb_` ve `gb_`
# önekleri ilan sayfasının iki bölümünü gösterir: kısa bilgi kutusu ve genel bakış. Aynı bilgi iki yerde de varsa
# biri seçildi (4. bölüm).
#
# Aşağıdaki sözlük her özniteliği bir satırla açıklar; sonraki hücre onu tabloya çevirir ve her özniteliğin kaç
# farklı değer aldığını sayar.

# %%
FEATURE_NOTES = {
    "model": "araç modeli adı, ör. 320i Sport Line",
    "series": "seri, ör. 3 Serisi, A4",
    "brand": "marka: bmw ya da audi",
    "kb_body_type": "kasa tipi: Sedan, Hatchback/5, Coupe ...",
    "kb_drivetrain": "çekiş tipi",
    "segment": "araç sınıfı B-F ya da S (spor); seriden türetildi",
    "kb_transmission": "vites tipi",
    "kb_fuel": "yakıt tipi",
    "roof_state": "tavanın durumu: orijinal, lokal boyalı, boyalı ya da değişen",
    "hood_state": "motor kaputunun durumu (aynı dört değer)",
    "trunk_state": "bagaj kapağının durumu (aynı dört değer)",
    "vehicle_age": "yaş (yıl): tarama yılı eksi model yılı",
    "gb_mileage": "kilometre",
    "power_hp_val": "motor gücü (hp); aralıkta iki sınırın ortalaması",
    "engine_cc_val": "motor hacmi (cc); aralıkta üst sınır",
    "door_changed": "değişen kapı sayısı (0-4)",
    "door_painted": "boyalı kapı sayısı (0-4)",
    "door_local": "lokal boyalı kapı sayısı (0-4)",
    "fender_changed": "değişen çamurluk sayısı (0-4)",
    "fender_painted": "boyalı çamurluk sayısı (0-4)",
    "fender_local": "lokal boyalı çamurluk sayısı (0-4)",
    "bumper_changed": "değişen tampon sayısı (0-2)",
    "bumper_painted": "boyalı tampon sayısı (0-2)",
    "bumper_local": "lokal boyalı tampon sayısı (0-2)",
    "is_heavy_damaged": "ağır hasar kaydı: 1 var, 0 yok ya da belirtilmemiş",
}

# %%
GROUP_TR = {"text": "metin", "cat": "kategorik", "num": "sayısal"}   # yalnız gösterim için

feature_table = pd.DataFrame({
    "group": ["text"] * len(data.TEXT) + ["cat"] * len(data.CAT) + ["num"] * len(data.NUM),
    "note": [FEATURE_NOTES[column] for column in data.FEATURES],
    "n_values": listings[data.FEATURES].nunique(),
}, index=data.FEATURES)
print(len(data.FEATURES), "öznitelik")

feature_table.assign(group=feature_table["group"].map(GROUP_TR)).rename_axis("kolon").rename(
    columns={"group": "tür", "note": "ne", "n_values": "farklı değer"})

# %% [markdown]
# **Ne görüyoruz.** Aracın kimliği iki metin kolonuyla geliyor: seri ve araç modeli adı. Araç modeli adı seriden çok
# daha ince bir ayrım taşıyor (farklı değer sayısına bakın). Hasar, 13 parçanın bayrakları yerine 3 durum ve 9 sayı
# kolonuyla, bir de ağır hasar kaydıyla giriyor. Kategorik kolonların farklı değer sayısına `missing` kategorisi de
# dahil.
#
# Tek parçaların durumu: tavan, kaput ve bagaj ilanlarda hangi durumda?

# %%
STATE_TR = {"original": "orijinal", "local": "lokal boyalı", "painted": "boyalı", "changed": "değişen"}

state_counts = pd.DataFrame({column: listings[column].value_counts() for column in data.SINGLE_PANELS})
state_counts.reindex(list(STATE_TR)).rename(index=STATE_TR, columns={"roof_state": "tavan", "hood_state": "kaput",
                                                                     "trunk_state": "bagaj"})

# %% [markdown]
# **Ne görüyoruz.** Tavan neredeyse hiç işlem görmemiş. Kaput üç tek parçanın en sık işlem göreni: boyalı ve
# değişen kaput tavan ve bagajdan belirgin biçimde daha sık.

# %% [markdown]
# ## 1. Tekilleştirme ve sızıntı
#
# **Soru.** Tarama satırları tekil ilanlara nasıl iniyor, veri hangi sınırlarla toplandı ve `ad_id`'nin göremediği
# tekrar, yani yeni numarayla yeniden yayımlanmış aynı araç, ne kadar? Sonuncusu bir sızıntı riskidir: aynı araç
# çapraz doğrulamada hem eğitim hem test tarafına düşerse tahmin modeli o aracın fiyatını önceden görmüş olur ve
# başarısı olduğundan iyi görünür.
#
# ### 1.1 Satırlar ve ilanlar
#
# İlk adım basit bir sayım: kaç tarama satırı, kaç ilan, aradaki fark kaç satır.

# %%
n_snapshot_rows = len(all_rows)
n_listings = len(listings)

print("Tarama satırı:", n_snapshot_rows)
print("İlan:", n_listings)
print("Aynı ilanın öteki taramalardaki satırları:", n_snapshot_rows - n_listings)

# %% [markdown]
# Aradaki fark, aynı ilanın birden çok taramada görülmesinden geliyor. Her ilanın yalnız en son satırı tutuluyor.
#
# ### 1.2 Aynı ilan, değişen fiyat
#
# Yeniden görülen bir ilanın fiyatı değişmiş olabilir. Her ilanın satırlarını tarih sırasına koyup ilan başına dört
# şey sayıyoruz: kaç taramada görüldüğü, kaç farklı fiyatı olduğu, ilk ve son fiyatı.

# %%
per_ad = all_rows.sort_values(["ad_id", "search_date"]).groupby("ad_id").agg(
    n_snapshots=("search_date", "nunique"),
    n_prices=("price", "nunique"),
    first_price=("price", "first"),
    last_price=("price", "last"),
)
print("İlan sayısı:", len(per_ad))

# %% [markdown]
# Bu tablodan dört grup çıkar. Birden çok taramada görülen ilanlardan fiyatı değişenler; bunların içinde son fiyatı
# ilkinden düşük olanlar (indirim), yüksek olanlar (zam) ve fiyatı değişip sonunda ilk fiyatına dönenler.

# %%
seen_again = per_ad["n_snapshots"] > 1
price_changed = seen_again & (per_ad["n_prices"] > 1)
price_cut = seen_again & (per_ad["last_price"] < per_ad["first_price"])
price_rise = seen_again & (per_ad["last_price"] > per_ad["first_price"])
price_returned = price_changed & ~price_cut & ~price_rise

# %% [markdown]
# Her grubun ilan sayısı ve bütün ilanlara oranı:

# %%
price_change_counts = pd.Series({"seen_again": seen_again.sum(), "changed": price_changed.sum(),
                                 "cuts": price_cut.sum(), "rises": price_rise.sum(),
                                 "returned": price_returned.sum()})
price_change_table = pd.DataFrame({"listings": price_change_counts,
                                   "pct": (100 * price_change_counts / n_listings).round(1)})

price_change_table.rename(
    index={"seen_again": "birden çok taramada görülen", "changed": "fiyatı değişen", "cuts": "indirim",
           "rises": "zam", "returned": "değişip ilk fiyatına dönen"},
    columns={"listings": "ilan", "pct": "bütün ilanlara oranı (%)"})

# %% [markdown]
# **Ne görüyoruz.** İlanların önemli bir kısmı birden çok taramada görülmüş ve bunların bir bölümünün fiyatı
# değişmiş. İndirim zamdan daha sık; değişip ilk fiyatına dönen ilan çok az. Bu fiyat geçmişi bilgi taşıyor ama
# tahmin modeli kullanmıyor: her ilanın yalnız son satırı, yani son fiyatı, tahmin modeline giriyor.
#
# ### 1.3 Plaka kapsamı
#
# `data.load_rows` yalnız TR plakalı satırları alıyor. Dışarıda neyin kaldığını görmek için veritabanından fiyatı
# 0'dan büyük bütün satırların iki kolonunu okuyoruz: `ad_id` ve plaka. Plaka değerleri sitedeki gibi: TR plakası,
# mavi plaka (Türkiye'de oturan yabancıların aracı; vergi rejimi farklı) ya da boş. `cleaning.plate_kind` her değeri
# kısa bir kimliğe çevirir (`tr`, `blue`, `empty`); veride hiç görülmemiş bir plaka değeri gelirse durur.

# %%
plate_rows = data.query("SELECT ad_id, gb_plate_origin FROM car_listings WHERE price > 0")
plate_rows["kind"] = cleaning.plate_kind(plate_rows["gb_plate_origin"])
PLATE_TR = {"tr": "TR plakalı", "blue": "mavi plakalı", "empty": "plaka bilgisi boş"}   # yalnız gösterim için

plate_table = plate_rows.groupby("kind").agg(rows=("ad_id", "size"), listings=("ad_id", "nunique"))
plate_table = plate_table.sort_values("rows", ascending=False)
print("Fiyatı 0'dan büyük satır:", len(plate_rows))

plate_table.rename(index=PLATE_TR, columns={"rows": "satır", "listings": "ilan"}).rename_axis("plaka")

# %% [markdown]
# Bir ilan bir taramada boş plakayla, başka bir taramada TR plakayla görünebilir. Bu yüzden ilan başına iki soru
# soruyoruz: hiç TR satırı var mı, satırlarının hepsi TR mi? Hiç TR satırı olmayan ilan tahmin modeline hiç girmez.

# %%
plate_rows["is_tr"] = plate_rows["kind"] == "tr"
ad_plates = plate_rows.groupby("ad_id")["is_tr"].agg(has_tr="any", all_tr="all")
dropped = ~ad_plates["has_tr"]                       # hiç TR satırı yok: dışarıda
mixed = ad_plates["has_tr"] & ~ad_plates["all_tr"]   # hem TR hem başka plakalı satırı var

print("Hiç TR satırı olmayan ilan:", dropped.sum())
print("Hem TR hem başka plakalı satırı olan ilan:", mixed.sum())

dropped_rows = plate_rows[plate_rows["ad_id"].isin(ad_plates.index[dropped])]
dropped_kinds = dropped_rows.groupby("ad_id")["kind"].agg(lambda kinds: "+".join(sorted(set(kinds))))

dropped_by_plate = dropped_kinds.value_counts()
dropped_by_plate.rename(index=PLATE_TR).rename_axis("plaka").rename("dışarıda kalan ilan").to_frame()

# %% [markdown]
# **Ne görüyoruz.** Fiyatı olan satırların neredeyse hepsi TR plakalı. Dışarıda kalan ilanlar mavi plakalı ya da
# plaka bilgisi boş olanlar; hiçbiri iki türle birden görülmemiş. Mavi plakalılar farklı vergi rejimine girdiği için,
# plakası boş olanlar hangi rejime girdiği bilinmediği için alınmadı. Plakası bir taramada boş görünen ilanların bir
# kısmı başka bir taramada TR plakalı; bunlar tahmin modeline TR satırlarıyla giriyor.
#
# ### 1.4 Toplama filtreleri
#
# Veri sitenin bütün ilanları değil: veri toplama kodu belirli filtrelerle arama yaptı. Filtreler
# `scraper/collection_config.json` dosyasında; toplama kodu da aynı dosyayı okuyor, burada yalnız okunuyor. Fiyat
# aralığı marka başına tanımlı; kendi aralığı olmayan bir marka `DEFAULT` aralığını alır.

# %%
config = json.loads(data.COLLECTION_CONFIG.read_text(encoding="utf-8"))
listing_query = config["listing_query"]
brand_ranges = [config["brands"].get(brand, config["brands"]["DEFAULT"]) for brand in config["selected_brands"]]

filters = {"brands": config["selected_brands"],
           "price_min": min(r["min"] for r in brand_ranges),
           "price_max": max(r["max"] for r in brand_ranges),
           "max_km": listing_query["max_km"], "min_year": listing_query["min_year"],
           "fuels": listing_query["fuels"], "category": listing_query["category"]}

pd.Series(filters).to_frame("değer").rename_axis("filtre").rename(index={
    "brands": "markalar", "price_min": "en düşük fiyat (₺)", "price_max": "en yüksek fiyat (₺)",
    "max_km": "en fazla km", "min_year": "en eski model yılı", "fuels": "yakıtlar", "category": "kategori"})

# %% [markdown]
# Filtrelerin verideki izi. Önce sınırlar: veride filtrenin dışına çıkan bir değer olsaydı ya filtre değişmiş ya da
# onu okuyan kod bozuk olurdu.

# %%
price = listings["price"]
limits = pd.DataFrame({
    "filter": [filters["price_min"], filters["price_max"], filters["max_km"], filters["min_year"]],
    "data": [price.min(), price.max(), listings["gb_mileage"].max(), listings["gb_year"].min()],
}, index=["price_min", "price_max", "km_max", "year_min"]).astype(int)

limits.rename(columns={"filter": "filtre", "data": "veride"}, index={
    "price_min": "en düşük fiyat (₺)", "price_max": "en yüksek fiyat (₺)", "km_max": "en yüksek km",
    "year_min": "en eski model yılı"})

# %% [markdown]
# Sonra sınırlara dayanan ilanlar. En büyük yaş, son taramanın yılı eksi en eski model yılı: veride bundan yaşlı
# araç olamaz. SUV sayısı kategori filtresinin izi (`kb_body_type`).

# %%
footprint = pd.Series({
    "at_cap": (price == filters["price_max"]).sum(),
    "within_1pct_of_cap": (price >= 0.99 * filters["price_max"]).sum(),
    "in_min_year": (listings["gb_year"] == filters["min_year"]).sum(),
    "max_age": listings["search_date"].max().year - filters["min_year"],
    "suv": (listings["kb_body_type"] == "SUV").sum(),
})

footprint.rename({"at_cap": "tam tavanda (ilan)", "within_1pct_of_cap": "tavanın %1 yakınında (ilan)",
                  "in_min_year": "en eski model yılında (ilan)", "max_age": "olabilecek en büyük yaş",
                  "suv": "SUV (ilan)"}).to_frame("veride")

# %%
listings["kb_fuel"].value_counts().rename_axis("yakıt").rename("ilan").to_frame()

# %% [markdown]
# **Ne görüyoruz.** Üç sonuç var.
#
# - **Fiyat sağdan kesik.** En pahalı ilan tam tavanda; tavanda ve tavanın hemen altında ilanlar var, üstünde hiç yok.
#   Tavanın üstündeki araçlar veride değil; en pahalı uçtaki tahminler bu sınırla birlikte okunmalı.
# - **Yaş toplama sınırına dayanıyor.** En eski model yılında da ilan var; daha eski araçlar toplanmadı. En yaşlı yaş
#   grubu doğal bir uç değil, toplama sınırı.
# - **Gövde ve yakıt.** Yalnız otomobil kategorisi toplandı: veride yalnız birkaç SUV var. Yakıt filtresi elektrikliyi
#   dışarıda bırakıyor: yakıt tablosunda elektrikli yok. Filtredeki "LPG" veride "LPG & Benzin" olarak görünüyor.
#
# %% [markdown]
# ## 2. Motor kuralı: aralıktan tek sayıya
#
# **Soru.** Site motor hacmini ve gücünü ilanların bir kısmında kesin değer, bir kısmında aralık olarak veriyor (ör.
# 1401-1600 cc). Tahmin modeli tek sayı istiyor. Aralığın alt sınırı mı, orta noktası mı, üst sınırı mı
# kullanılmalı? Seçilen kural: **hacim = üst sınır, güç = iki sınırın ortalaması** (orta nokta). Burada bu kural
# veriyle sınanıyor. Fiyat hiç kullanılmıyor; kural fiyattan bilgi taşıyamaz.
#
# ### 2.1 Kesin, aralıklı ve kural
#
# Veritabanındaki `engine_cc_val` ve `power_hp_val` kolonları aralığın orta noktası; `data.add_features` hacimde
# bunun yerine üst sınırı yazar. İki ölçüyü alt alta tek bir tabloda toplayıp her satırı **kesin** (aralık değil ve
# değeri var), **aralıklı** (bazıları açık uçlu: yalnız bir sınırı var) ya da **değer yok** olarak sayıyoruz.

# %%
for column in ["engine_cc_val", "power_hp_val"]:
    rule_value, db_value = listings[column], raw_listings[column]
    differs = (rule_value != db_value) & rule_value.notna() & db_value.notna()
    print(f"{column}: {differs.sum()} ilanda veritabanındaki değerden farklı")

MEASURES = {"engine_cc": "hacim (cc)", "power_hp": "güç (hp)"}   # kimlik -> gösterilen ad
bounds = pd.concat([pd.DataFrame({"measure": measure,
                                  "model": listings["model"],
                                  "low": listings[f"{measure}_low"],
                                  "up": listings[f"{measure}_up"],
                                  "is_range": listings[f"{measure}_is_range"].fillna(False).astype(bool)})
                    for measure in MEASURES], ignore_index=True)
bounds["is_exact"] = ~bounds["is_range"] & bounds["up"].notna()
bounds["is_open_ended"] = bounds["is_range"] & (bounds["low"].isna() != bounds["up"].isna())
bounds["has_no_value"] = bounds["low"].isna() & bounds["up"].isna()

split_counts = bounds.groupby("measure")[["is_exact", "is_range", "is_open_ended", "has_no_value"]].sum()
split_counts.rename(index=MEASURES, columns={"is_exact": "kesin", "is_range": "aralıklı",
                                             "is_open_ended": "aralıklı: açık uçlu",
                                             "has_no_value": "değer yok"}).rename_axis("ölçü")

# %% [markdown]
# **Ne görüyoruz.** Güçte kural veritabanıyla aynı değeri veriyor; hacimde ise aralık verilmiş ilanlarda orta nokta
# yerine üst sınır alınıyor. İki ölçüde de ilanların kayda değer bir kısmı aralıklı; açık uçlu aralık az ve orada
# tahmin modeli bilinen tek sınırı kullanıyor.
#
# ### 2.2 Üç adayın sınanması
#
# Aralıklı bir ilanın gerçek değerini bilmiyoruz. En iyi vekili, aynı araç modelinin değeri kesin verilmiş ilanları:
# onların medyanı o araç modelinin **referansı**. Karşılaştırmaya yalnız iki sınırı da bilinen ve araç modelinin en
# az bir kesin değerli ilanı olan aralıklı ilanlar girer. Her aday için referanstan mutlak uzaklığın medyanını ve
# referansın kendi aralığındaki **konum** = (referans − alt sınır) / (üst sınır − alt sınır) dağılımını hesaplıyoruz
# (0 alt sınır, 1 üst sınır).

# %%
exact = bounds[bounds["is_exact"]]
reference = exact.groupby(["measure", "model"])["up"].median().rename("reference").reset_index()

ranged = bounds[bounds["is_range"] & bounds["low"].notna() & bounds["up"].notna()]
ranged = ranged.merge(reference, on=["measure", "model"], how="left")
ranged = ranged[ranged["reference"].notna()].copy()

CANDIDATES = {"lower": "alt sınır", "mid": "orta nokta", "upper": "üst sınır"}   # kimlik -> gösterilen ad
CHOSEN = {"engine_cc": "upper", "power_hp": "mid"}                                 # projenin kuralı

ranged["lower"] = (ranged["low"] - ranged["reference"]).abs()
ranged["mid"] = ((ranged["low"] + ranged["up"]) / 2 - ranged["reference"]).abs()
ranged["upper"] = (ranged["up"] - ranged["reference"]).abs()

median_gaps = ranged.groupby("measure")[list(CANDIDATES)].median()
gap_table = median_gaps.assign(chosen=pd.Series(CHOSEN), closest=median_gaps.idxmin(axis=1))

width = ranged["up"] - ranged["low"]
ranged["position"] = (ranged["reference"] - ranged["low"]) / width.where(width > 0)   # genişliği 0 olan yok sayılır
ranged["inside"] = (ranged["reference"] >= ranged["low"]) & (ranged["reference"] <= ranged["up"])

position_table = ranged.groupby("measure")["position"].quantile([0.25, 0.5, 0.75]).unstack().round(3)
position_table["inside_pct"] = (100 * ranged.groupby("measure")["inside"].mean()).round(1)

display(gap_table.replace({"chosen": CANDIDATES, "closest": CANDIDATES}).rename(
    index=MEASURES, columns={**CANDIDATES, "chosen": "seçilen", "closest": "en yakın"}).rename_axis("ölçü"))
position_table.rename(index=MEASURES, columns={0.25: "konum: alt çeyrek", 0.5: "konum: medyan",
                                               0.75: "konum: üst çeyrek", "inside_pct": "aralığın içinde (%)"}
                      ).rename_axis("ölçü")

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, (measure, label) in zip(axes, MEASURES.items()):
    part = ranged[ranged["measure"] == measure]
    ax.boxplot([part[c] for c in CANDIDATES], whis=(5, 95), showfliers=False)
    ax.set_xticks([1, 2, 3], [name + ("\n(seçilen)" if c == CHOSEN[measure] else "")
                              for c, name in CANDIDATES.items()])
    ax.set_title(f"{label}: {len(part)} referanslı aralıklı ilan", fontsize=10)
    ax.set_ylabel("|aday - referans|")
    ax.set_ylim(bottom=0)
fig.suptitle("Aralıktan tek sayıya: adayın aynı araç modelinin kesin değerinden uzaklığı", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Ne görüyoruz.** Hacimde üst sınır referansa öteki iki adaydan çok daha yakın ve referans neredeyse hep aralığın
# üst ucunda: "1.6" diye satılan motorların gerçek hacmi etiketin birkaç cc altında olduğundan gerçek hacim üst
# sınırın dibinde kümeleniyor. Güçte böyle bir etiket yok; konum aralığın içine dağılıyor ve orta nokta en yakın
# aday. İki ölçüde de projenin seçtiği kural veriyle uyumlu.

# %% [markdown]
# ## 3. Belirtilmemiş paneller
#
# **Soru.** Site her ilan için 13 kaporta parçasının her birine beş cevaptan birini veriyor: orijinal, belirtilmemiş,
# boyalı, lokal boyalı, değişmiş. Veritabanı her parçayı üç bayrakla tutar (`degisen`, `boyali`, `lokal`);
# "belirtilmemiş" cevabında üç bayrak da boş kalır (`tests/lib/test_real_data.py` ham `details.jsonl` sayfalarındaki
# cevapların veritabanındaki bayraklarla bire bir aynı olduğunu ve üç bayrağı birden boş olan parçanın tam olarak
# "belirtilmemiş" cevabına karşılık geldiğini sınar). `data.add_features` boş bayrağı 0 sayar, yani belirtilmemiş parça
# tahmin modeline orijinal görünür. Kaç parça ve kaç ilan belirtilmemiş cevap taşıyor?

# %%
damage_maps = json.loads(data.DAMAGE_MAPPINGS.read_text(encoding="utf-8"))
panel_map = damage_maps["panels"]
status_map = damage_maps["statuses"]
status_columns = list(panel_map.values())
unspecified = status_map["Belirtilmemiş"]

panel_answers = {}
for column in status_columns:
    prefix = cleaning.flag_prefix(column)
    flags = [f"{prefix}_{suffix}" for suffix in cleaning.FLAG_OF_ANSWER.values()]
    changed = raw_listings[f"{prefix}_degisen"].fillna(0) == 1
    painted = raw_listings[f"{prefix}_boyali"].fillna(0) == 1
    local = raw_listings[f"{prefix}_lokal"].fillna(0) == 1
    all_empty = raw_listings[flags].isna().all(axis=1)
    panel_answers[column] = np.select(
        [changed, painted, local, all_empty],
        [status_map["Değişmiş"], status_map["Boyalı"], status_map["Lokal boyalı"], unspecified],
        default=status_map["Orjinal"],
    )
answers = pd.DataFrame(panel_answers, index=raw_listings.index)

n_panel_answers = int(answers.notna().sum().sum())
n_unspecified = int((answers == unspecified).sum().sum())
print(f"Parça cevabı: {n_panel_answers}, belirtilmemiş: {n_unspecified} (%{100 * n_unspecified / n_panel_answers:.1f})")

site_label = {code: label for label, code in status_map.items()}
display(answers.stack().value_counts().rename(index=site_label).rename_axis("cevap").rename("parça").to_frame())

unspecified_per_listing = (answers == unspecified).sum(axis=1)
print("En az bir parçası belirtilmemiş ilan:", int((unspecified_per_listing > 0).sum()))
print("13 parçasının hepsi belirtilmemiş ilan:", int((unspecified_per_listing == len(status_columns)).sum()))

per_listing_counts = unspecified_per_listing.value_counts().sort_index()
per_listing_counts.rename_axis("belirtilmemiş parça sayısı").rename("ilan").to_frame().T

# %% [markdown]
# **Ne görüyoruz.** Belirtilmemiş, orijinalden sonra en sık cevap. İlanlara göre dağılım iki uçlu: ilanların
# çoğunda hiç belirtilmemiş parça yok; bir grup ilanda 13 parçanın hepsi belirtilmemiş (satıcı hasar şemasını hiç
# doldurmamış). Arada kalanların çoğunda parçaların çoğu belirtilmemiş: satıcı yalnız birkaç parçayı işaretlemiş.
# Tahmin modeli bu ilanların belirtilmemiş parçalarını orijinal görüyor; hasarlı olup bunu yazmamış bir satıcının
# aracı tahmin modeline hasarsız görünür.

# %% [markdown]
# ## 4. Eksiklik
#
# **Soru.** Hangi ham kolonlar boş, hangileri birlikte boş, kb/gb ikizlerinden hangisi tutuldu ve her ham kolon
# tahmin modeline neden girdi ya da neden atıldı? Bu bölüm türetme yapılmamış ilan tablosuna (`raw_listings`) bakar:
# `"missing"` ile doldurulmuş hâl boşlukları gizlerdi.
#
# ### 4.1 Boşluk ile "belirtilmemiş" ayrı şeyler
#
# Bazı kolonlarda boş değer eksik veri değil, sayfanın "belirtilmemiş" cevabı: ağır hasar kaydı (iki sekmede), ilk
# sahip bilgisi, 39 parça bayrağı ve hasar sayaçları. Tahmin modeli bu bilinmeyeni bilinçli bir kararla "yok" okur:
# hayır ya da 0. Bu kolonların listesi veritabanı kolunun doldurma kurallarından okunuyor (`data.FILL_RULES`).
# Bu kolonlar eksik listesine ve bloklara girmez; boş payları burada ayrıca gösteriliyor.

# %%
fill_rules = json.loads(data.FILL_RULES.read_text(encoding="utf-8"))
coded = [column for rule in fill_rules["fill"] for column in rule["columns"]]
coded_pct = (100 * raw_listings[coded].isna().mean()).round(1)
panel_flags = [column for column in coded if column.endswith(("_degisen", "_boyali", "_lokal"))]
counters = [column for column in coded if column.startswith("count_")]
print(len(coded), "kolon;", len(panel_flags), "tanesi parça bayrağı")

pd.Series({"heavy_damage": coded_pct["is_heavy_damaged"], "kb_heavy_damage": coded_pct["kb_is_heavy_damaged"],
           "first_owner": coded_pct["gb_is_first_owner"], "panel_min": coded_pct[panel_flags].min(),
           "panel_max": coded_pct[panel_flags].max(), "counter_max": coded_pct[counters].max()}).rename({
    "heavy_damage": "ağır hasar kaydı", "kb_heavy_damage": "ağır hasar kaydı (kısa bilgi)",
    "first_owner": "ilk sahip", "panel_min": "parça bayrağı: en az", "panel_max": "parça bayrağı: en çok",
    "counter_max": "hasar sayacı: en çok"}).to_frame("belirtilmemiş (%)")

# %% [markdown]
# **Ne görüyoruz.** Ağır hasar kaydı ilanların çoğunda belirtilmemiş; parça bayrakları her parçada ilanların küçük
# bir kısmında. İlk sahip bilgisi ve hasar sayaçları neredeyse hiç boş değil.
#
# ### 4.2 Her ham kolon nereye gitti
#
# Geri kalan ham kolonlardaki boşluk rastgele değil: teknik özellik kolonları katalog eşleşmesinin tutmadığı
# ilanlarda **birlikte boş bloklar** hâlinde geliyor (%98,8 ve üstü birlikte boş). Ayrıca sayfadaki bilgi
# kısa bilgi (`kb_`) ve genel bakış (`gb_`) sekmelerinde **ikiz kolonlar** olarak tekrar edebiliyor; genel kasa tipi
# için `kb_body_type` tutulup koltuk sayısıyla bölünmüş `gb_body_type` dahil ikizler atılıyor.
#
# Her ham kolon (`id` dışında) aşağıdaki sınıflardan tam birine atanır (sıra önceliktir):
#
# | sınıf | koşul |
# |---|---|
# | tahmin modelinde | bir özniteliğin kaynağı (doğrudan ya da türetilerek) |
# | hedef | `price` |
# | kimlik / metin / zaman | ilan numarası, adres, başlık, konum, açıklama, tarih gibi kolonlar (`IDENTITY`) |
# | türetilmiş tekrar | başka kolonlardan türeyen bilgi (`DERIVED`) |
# | kb/gb ikizi | ikiz çiftin atılan tarafı |
# | yarı sabit | en sık değer ilanların en az %99'unda |
# | çoğu boş | %40'tan fazla boş |
# | birlikte boş blok | birlikte boş kalan teknik özellik bloklarından birinde |
# | kurala uymuyor, eklenmedi | hiçbirine uymayan dört kolon (`kb_color`, `kb_seller_type`, `kb_trade_available`, `gb_warranty_status`) |

# %%
BLOCK_RATE, BLOCK_DIST = 20, 0.02
missing_pct = 100 * raw_listings.drop(columns=coded).isna().mean()
blocks = missing.comissing_blocks(raw_listings, list(missing_pct[missing_pct > BLOCK_RATE].index), BLOCK_DIST)
block_of = {column: i for i, block in enumerate(blocks) for column in block}
min_co_missing = min(100 * missing.co_missing_share(raw_listings, block) for block in blocks)

FEATURE_SOURCES = {"vehicle_age": ["gb_year", "search_date"], "power_hp_val": ["power_hp_low", "power_hp_up"],
                   "engine_cc_val": ["engine_cc_up"], "segment": ["series", "model"]}
DAMAGE_FEATURES = ("roof_state", "hood_state", "trunk_state", "door_", "fender_", "bumper_")
flag_columns = [column for column in raw_listings.columns if column.endswith(("_degisen", "_boyali", "_lokal"))]

used = set()
for feature in data.FEATURES:
    used.update(flag_columns if feature.startswith(DAMAGE_FEATURES) else FEATURE_SOURCES.get(feature, [feature]))

TWIN_BY_HAND = {"gb_body_type": "kb daha genel: gb kasa tipini koltuk sayısıyla birleştiriyor"}
twins = missing.twin_table(raw_listings, used, TWIN_BY_HAND)
print(f"Birlikte boş blok: {len(blocks)} (en düşük birlikte boş %{min_co_missing:.1f}) | "
      f"kb/gb ikizi: {len(twins)} | modeldeki ham kolon: {len(used)}")

IDENTITY = ["ad_id", "url", "listing_date", "ad_title", "location", "scraped_at", "description_text", "eids_model"]
DERIVED = ["engine_cc_low", "engine_cc_val", "engine_cc_is_range", "power_hp_val", "power_hp_is_range",
           "count_changed", "count_painted", "count_local_painted", "kb_paint_change_summary"]

raw_columns = [column for column in raw_listings.columns if column != "id"]
props = pd.DataFrame(index=raw_columns)
props["missing_pct"] = 100 * raw_listings[raw_columns].isna().mean()
props["top_value_pct"] = [round(100 * raw_listings[c].value_counts(dropna=False, normalize=True).iloc[0], 1)
                          for c in raw_columns]

CLASSES = {"model": "tahmin modelinde", "target": "hedef", "identity": "kimlik / metin / zaman",
           "derived": "türetilmiş tekrar", "twin": "kb/gb ikizi", "quasi_constant": "yarı sabit",
           "mostly_missing": "çoğu boş", "block": "birlikte boş blok", "not_added": "kurala uymuyor, eklenmedi"}

conditions = [props.index.isin(used), props.index == "price", props.index.isin(IDENTITY),
              props.index.isin(DERIVED), props.index.isin(twins["dropped"]), props["top_value_pct"] >= 99.0,
              props["missing_pct"] > 40, props.index.isin(list(block_of))]
props["class"] = np.select(conditions, list(CLASSES)[:-1], default="not_added")

columns_of = {k: list(props.index[props["class"] == k]) for k in CLASSES}
shown = dict(columns_of)   # tabloda parça bayrakları tek tek yazılmaz, sayısı yazılır
flags_in_model = [column for column in columns_of["model"] if column in flag_columns]
shown["model"] = [column for column in columns_of["model"] if column not in flag_columns] + [
    f"{len(flags_in_model)} parça bayrağı (_degisen, _boyali, _lokal ile biten kolonlar)"]

class_table = pd.DataFrame({"n": [len(columns_of[k]) for k in CLASSES],
                            "columns": [", ".join(shown[k]) for k in CLASSES]}, index=list(CLASSES))
n_in_model = class_table.loc["model", "n"]
n_dropped = len(raw_columns) - n_in_model - class_table.loc["target", "n"]
print(f"{len(raw_columns)} ham kolon: {n_in_model} tahmin modelinde ({len(flag_columns)} tanesi parça bayrağı), "
      f"{class_table.loc['target', 'n']} hedef, {n_dropped} atıldı")

class_table.rename(index=CLASSES, columns={"n": "kolon", "columns": "kolonlar"}).rename_axis("sınıf")

# %% [markdown]
# **Ne görüyoruz.** Ham kolonların yaklaşık yarısı tahmin modeline giriyor; bunların çoğu parça bayrağı. Atılanların
# en büyük grubu birlikte boş bloklar; onları ikizler, türetilmiş tekrarlar ve kimlik / metin kolonları izliyor.
# Kurala uymayan dört kolon (`kb_color`, `kb_seller_type`, `kb_trade_available`, `gb_warranty_status`) `clean-notebooks`
# kaydında tek tek sınandı: satıcı tipi, takas ve garanti hatayı ölçülebilir biçimde değiştirmiyor, renk çok küçük
# bir katkı veriyor; bilerek dışarıda bırakıldılar.
#
# ### 4.3 Öznitelikler ne kadar boş
#
# Atılan kolonların aksine tahmin modelinin öznitelikleri neredeyse dolu. Türetmeden sonra her özniteliğin boş payı:
# sayısal öznitelikte boş değer, metin ve kategorik öznitelikte `"missing"` kategorisi. Sayısal özniteliklerde
# doldurma yapılmıyor; boş değer tahmin modeline boş gider.

# %%
missing_share = pd.Series({
    column: (listings[column].isna() if column in data.NUM else listings[column] == "missing").mean()
    for column in data.FEATURES})
feature_missing = (100 * missing_share).round(1).sort_values(ascending=False, kind="stable")
print("Hiç boş olmayan öznitelik:", (missing_share == 0).sum(), "/", len(missing_share))

has_missing = missing_share[missing_share > 0].index
feature_missing[feature_missing.index.isin(has_missing)].rename_axis("öznitelik").rename("boş (%)").to_frame()

# %% [markdown]
# **Ne görüyoruz.** Boşluk yalnız birkaç öznitelikte var ve hepsinde küçük: çekiş, güç, hacim ve kasa tipi. Geri
# kalan özniteliklerde hiç boş değer yok.

# %% [markdown]
# ## Özet: ön işleme ve filtreler
#
# Toplanan veriye tahmin modelinden önce sırasıyla şunlar uygulandı:
#
# 1. **Plaka:** yalnız TR plakalı satırlar alındı. Mavi plakalı ve plaka bilgisi boş ilanlar tümden dışarıda (1.3).
# 2. **Tekilleştirme:** `ad_id` başına en son tarama satırı (1.1). Fiyat geçmişi tahmin modeline girmiyor (1.2).
#    Farklı `ad_id` ile yeniden yayımlanan aynı araçlar ayıklanmadı (`clean-notebooks` teknik kaydında ölçüldü).
# 3. **"Belirtilmemiş" = yok:** belirtilmemiş parça orijinal, belirtilmemiş ağır hasar kaydı ağır hasarsız sayıldı
#    (3 ve 4.1).
# 4. **Motor aralığı → tek sayı:** hacim aralığın üst sınırı, güç alt ve üst sınırın ortalaması (2).
# 5. **Hasar:** 39 parça bayrağı 3 durum ve 9 sayı özniteliğine indirildi (Kurulum ve veri).
# 6. **Eksik değer:** sayısal özniteliklerde doldurma yok; kategorik boşluk ayrı bir `missing` kategorisi (4.3).
#    Birlikte boş bloklar, çoğu boş kolonlar, ikizler, kimlik ve türetilmiş kolonlar atıldı (4.2).
# 7. **Aykırı değer atılmadı:** fiyat, kilometre ve yaş kırpılmadı.
#
# Sonraki defterler `listings` tablosunun bu hâliyle çalışır.

# %% [markdown]
# ## Başlık sayıları
#
# Defterin sayıları tek tabloda, her biri hesaplandığı bölümle. Tablo iki iş görüyor: sonuçları bir arada gösteriyor
# ve defter yeniden çalıştırıldığında sayıların değişip değişmediği bu tablodan denetleniyor; bu yüzden kısa
# tutulmadı. Anahtarlar kod adı olduğu için İngilizce; yüzdeler yukarıdaki tablolardaki gibi yuvarlandı.

# %%
gaps = median_gaps.round(1)
n_all_unspecified = (unspecified_per_listing == len(status_columns)).sum()
rows = [
    ("snapshot_rows", int(n_snapshot_rows), "TR plakalı tarama satırı", "1.1"),
    ("listings", int(n_listings), "ilan (ad_id başına en son satır)", "1.1"),
    ("snapshots", int(listings["snap"].nunique()), "tarama", "Kurulum"),
    ("bmw_listings", int((listings["brand"] == "bmw").sum()), "BMW ilanı", "Kurulum"),
    ("audi_listings", int((listings["brand"] == "audi").sum()), "Audi ilanı", "Kurulum"),
    ("n_features", len(data.FEATURES), "tahmin modelinin özniteliği", "Kurulum"),
    ("seen_again_listings", int(seen_again.sum()), "birden çok taramada görülen ilan", "1.2"),
    ("price_changed_listings", int(price_changed.sum()), "fiyatı değişen ilan", "1.2"),
    ("plate_dropped_listings", int(dropped.sum()), "plakası yüzünden dışarıda kalan ilan", "1.3"),
    ("price_at_cap", int(footprint["at_cap"]), "fiyatı tam tavanda olan ilan", "1.4"),
    ("max_age", int(footprint["max_age"]), "olabilecek en büyük yaş", "1.4"),
    ("cc_ranged_listings", int(split_counts.loc["engine_cc", "is_range"]), "hacmi aralıklı ilan", "2.1"),
    ("hp_ranged_listings", int(split_counts.loc["power_hp", "is_range"]), "gücü aralıklı ilan", "2.1"),
    ("cc_gap_lower", float(gaps.loc["engine_cc", "lower"]), "hacim: alt sınırın medyan uzaklığı (cc)", "2.2"),
    ("cc_gap_mid", float(gaps.loc["engine_cc", "mid"]), "hacim: orta noktanın medyan uzaklığı (cc)", "2.2"),
    ("cc_gap_upper", float(gaps.loc["engine_cc", "upper"]), "hacim: üst sınırın medyan uzaklığı (cc)", "2.2"),
    ("hp_gap_lower", float(gaps.loc["power_hp", "lower"]), "güç: alt sınırın medyan uzaklığı (hp)", "2.2"),
    ("hp_gap_mid", float(gaps.loc["power_hp", "mid"]), "güç: orta noktanın medyan uzaklığı (hp)", "2.2"),
    ("hp_gap_upper", float(gaps.loc["power_hp", "upper"]), "güç: üst sınırın medyan uzaklığı (hp)", "2.2"),
    ("cc_inside_pct", float(position_table.loc["engine_cc", "inside_pct"]),
     "hacim: referans aralığın içinde (%)", "2.2"),
    ("hp_inside_pct", float(position_table.loc["power_hp", "inside_pct"]), "güç: referans aralığın içinde (%)", "2.2"),
    ("unspecified_panel_pct", float(round(100 * n_unspecified / n_panel_answers, 1)),
     "belirtilmemiş parça cevabı (%)", "3"),
    ("at_least_one_unspecified", int((unspecified_per_listing > 0).sum()),
     "en az bir parçası belirtilmemiş ilan", "3"),
    ("all_unspecified", int(n_all_unspecified), "13 parçası da belirtilmemiş ilan", "3"),
    ("heavy_damage_unspecified_pct", float(coded_pct["is_heavy_damaged"]), "ağır hasar kaydı belirtilmemiş (%)", "4.1"),
    ("raw_columns", len(raw_columns), "ham kolon", "4.2"),
    ("raw_columns_in_model", int(n_in_model), "tahmin modeline giren ham kolon", "4.2"),
    ("raw_columns_dropped", int(n_dropped), "atılan ham kolon", "4.2"),
    ("raw_columns_not_added", int(class_table.loc["not_added", "n"]),
     "hiçbir kurala uymayan, tahmin modeline eklenmeyen ham kolon", "4.2"),
]
headline = {key: value for key, value, _, _ in rows}

headline_table = pd.DataFrame(rows, columns=["key", "value", "description", "section"], dtype=object).set_index("key")
headline_table[["value", "section", "description"]].rename_axis("anahtar").rename(
    columns={"value": "değer", "section": "bölüm", "description": "ne"})
