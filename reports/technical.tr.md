# İkinci el araç fiyat analizi: teknik rapor

## 1. Veri ve temizlik protokolü

> Bu rapor 2026-01-18 – 2026-06-27 arasındaki 4 canlı taramadan elde edilen **29.988** tekil BMW ve Audi ilanını tek bir doğrulanmış analiz hattıyla inceler. Kat dışı değerlendirmede LightGBM (**₺109.776** MAE, **%6,49** MAPE) aynı model ve yıla bakan emsal medyanını (**₺191.224** MAE, **%11,20** MAPE) belirgin biçimde geçer; araca özel ölçek aralığı dönem içinde **%90,09** kapsama verir.

### 1.1 Kapsam ve tekrar eden kayıtların temizlenmesi
Ham veri **45.159** TR plakalı tarama satırından oluşur (plakasız veya mavi plakalı **76** ilan vergi rejimi farkı nedeniyle dışarıdadır). Her ilanın ilan numarasına göre son görüntüsü alınarak **29.988** tekil ilana inilir (**17.896** BMW, **12.092** Audi; medyan fiyat **₺1,54M**, ortalama **₺1,87M**).

Beş katlı çapraz doğrulama (`5-fold CV`) tekrar eden kayıtlardan arındırılmış tablo üzerinde kurulduğu için birden çok taramada görülen **10.831** ilanın aynı ilan numarasına ait kopyaları farklı katlara düşemez (farklı ilan numarasıyla yeniden yayımlanan araçlar ayıklanmamıştır). Toplama filtreleri üst fiyatı **₺6,5M** düzeyinde (`10` ilan tam tavanda) ve yaşı en fazla **21** yılda keser; elektrikli araçlar ve SUV'lar kapsam dışındadır.

### 1.2 Motor aralığı kuralı ve belirtilmemiş paneller
İlanların yaklaşık dörtte birinde motor hacmi (`7.865` ilan) ve gücü (`7.797` ilan) aralık olarak verilir. Kesin değerli aynı araç modelleri referans alındığında, hacim üst sınıra daha yakındır (üst sınır medyan sapması **5,0 cc**, orta nokta **95,5 cc**); güç ise orta noktaya yakındır (**7,0 hp** vs üst sınır **14,0 hp**). Hacimde üst sınır, güçte orta nokta kuralı bu referanslarla uyumludur.

![Motor kuralı doğrulaması: hacim üst sınır vs güç orta nokta](figures/tr-05-engine-rule.png)

Kaporta panel yanıtlarının **%15,3** oranı ve ağır hasar kaydının **%68,2** oranı boş veya belirtilmemiştir (ağır hasar alanı ilanların çoğunda sayfada yer almaz; `1.235` ilanda 13 panelin tamamı belirtilmemiştir). Bu boşluklar bilinçli olarak orijinal (`0`) işlenir. Ham **117** kolondan `1` tanesi hedef ilan fiyatı, **53** tanesi **25** model özniteliğini (`14` sayısal, `9` kategorik, `2` metin `TF-IDF+SVD`) üreten kaynak kolonlar, **63** tanesi ise elenen kimlik, tekrar ve birlikte boş kalan bloklardır.

**Modele giren 25 öznitelik:**

| tür | adet | kolonlar |
|---|---:|---|
| Sayısal | 14 | `vehicle_age`, `gb_mileage`, `power_hp_val`, `engine_cc_val`, `door_changed`, `door_painted`, `door_local`, `fender_changed`, `fender_painted`, `fender_local`, `bumper_changed`, `bumper_painted`, `bumper_local`, `is_heavy_damaged` |
| Kategorik | 9 | `brand`, `kb_body_type`, `kb_drivetrain`, `segment`, `kb_transmission`, `kb_fuel`, `roof_state`, `hood_state`, `trunk_state` |
| Metin (TF-IDF+SVD) | 2 | `model`, `series` |

**Elenen 63 kolon grubu:** aynı bilginin ikiz kaynak çiftlerinden boşluk oranı yüksek olan veya daha dar kapsamlı ikiz (ör. `gb_drivetrain` **%74,0** boşken `kb_drivetrain` **%1,5** boş) atılır; katalog bloğu kolonları `%98,8–100` oranında birlikte boş kalır. Grup F, son mühendislik değerleriyle değiştirilen ara motor/özet kolonlarını listeler.

| grup | gerekçe | kolon | örnek kolonlar |
|---|---|---:|---|
| A | Yarı-sabit (en sık değer ≥ %99) | 4 | `kb_condition`, `gb_usage_type`, `gb_is_first_owner`, `gb_plate_origin` |
| B | `kb_` / `gb_` çift kaynak ikizi | 11 | `kb_year`, `kb_mileage`, `gb_transmission`, `gb_fuel`, `gb_body_type`, `gb_color` … |
| C | Kimlik / metin / zaman | 8 | `listing_date`, `ad_title`, `location`, `eids_model`, `url`, `scraped_at` … |
| D | Eksik > %40 | 5 | `gb_mtv_yearly`, `tramer_fee`, `transmission_brand`, `gb_kasko_avg`, `gb_traffic_insurance_avg` |
| E | Birlikte eksik katalog bloğu | 22 | `kb_fuel_cons_avg`, `kb_fuel_tank`, `gb_segment`, `torque_nm`, `cylinder_count`, `max_speed_kmh` … |
| F | Türetilmiş / özet tekrar | 9 | `engine_cc_low`, `engine_cc_val`, `engine_cc_is_range`, `power_hp_val`, `power_hp_is_range`, `count_changed` … |
| G | Ek sinyalsiz / kapsam dışı | 4 | `kb_color`, `kb_trade_available`, `kb_seller_type`, `gb_warranty_status` |

## 2. Fiyatı ne belirliyor: piyasa yapısı ve hedonik model

### 2.1 Hedef dönüşümü ve öznitelik bağlılığı
Ham fiyat dağılımı belirgin biçimde sağa çarpıktır (**1,62**); `log1p(fiyat)` dönüşümü çarpıklığı **0,28** düzeyine indirerek görece hata ağırlığını dengeler. Kategorik özniteliklerde `model → seri` yönlü Theil's U belirsizlik azalması **0,999**, tersi ise **0,387** olur; yani marka ve seri bilgisi model adının içindedir. Sitenin bozuk ham `G` segmenti (`215` 2 Serisi ilanı) yerine seri ve model adından türetilen temiz segment kullanılır. Sayısal öznitelikler arasında en güçlü Spearman korelasyonu yaş ile kilometre arasındadır (**0,736**).

![Fiyat ve temel sayısal özniteliklerde Spearman korelasyon ısı haritası](figures/tr-13-spearman.png)

Seri × segment matrisi fiyatların B segmentinden üst ve spor sınıflara doğru nasıl kademelendiğini, siyah noktayla işaretli tek ilanlık hücrelerin ise nadir ve yüksek varyanslı nişleri oluşturduğunu gösterir.

![Seri × segment medyan fiyat matrisi](figures/tr-14-series-segment.png)

### 2.2 Yedi basamaklı hedonik R² merdiveni
Eksiksiz motor bilgisi olan **29.554** ilanda (**735** araç modeli kümesi, araç modeli bazında kümeli standart hatalarla) `log1p(fiyat)` regresyonları kimlik ve durumun ortak yapısını ayrıştırır:
- Yalnız kaba kimlik (segment, marka, yakıt, vites): kat dışı R² **0,38**
- Yalnız araç modeli adı: **0,83** · tam kimlik (+ motor + kontroller): **0,86**
- Yalnız durum (yaş, km, hasar): **0,73** · durum + motor: **0,87**
- Durum + motor + segment kontrolü: **0,93** · durum + motor + araç modeli kontrolü: **0,96**

Varyans ayrıştırması benzersiz durum katkısını **0,1049**, benzersiz kimlik katkısını **0,2303**, ikisinin ortak payını ise **0,6260** olarak verir.

![Yedi hedonik spesifikasyonun kat dışı R² merdiveni](figures/tr-06-hedonic-ladder.png)

### 2.3 Kontrollü etkiler ve doğrusal olmayan örüntüler
Tipik araç merkezinde (`11` yaş, `181.000` km) ve **aynı araç modeli içinde** hesaplanan yıllık yaş farkı **−%5,8**, 100 bin km farkı **−%14,8**, ağır hasar kaydı **−%12,5**, değişen parça **−%3,1**, boyalı parça **−%1,0** olarak ölçülür. Kimlik kontrolsüz bakıldığında km etkisi zayıflar (**−%10,2**) ve `+100 hp` sınıf etkisini yutarak **+%50,2** görünür. Aynı araç modeli içinde `+100 hp` (**+%19,3**) ve `+1 litre` (**+%5,97**) dar değişim aralıkları nedeniyle geniş belirsizlik taşır. Esnek yıllık basamaklarda yaş farkı 5–10 yaşta **−%6,8**, 15–20 yaşta **−%4,7** düzeyindedir; boyalı parça ilk parçada **−%2,3** ile en belirgin düşüşü verir.

![Segment kontrolü ve araç modeli kontrolü altında hedonik etkiler](figures/tr-02-hedonic-effects.png)

| terim | segment kontrolü [%95 GA] | araç modeli kontrolü [%95 GA] |
|---|---:|---:|
| Yaş (+1 yıl) | −%6,64 [−%6,92, −%6,37] | −%5,80 [−%6,33, −%5,27] |
| Yaş² | +%0,08 [+%0,04, +%0,13] | +%0,03 [−%0,03, +%0,08] |
| Kilometre (+100 bin) | −%15,11 [−%15,81, −%14,40] | −%14,83 [−%15,31, −%14,34] |
| Kilometre² | +%1,56 [+%1,08, +%2,05] | +%1,67 [+%1,34, +%2,01] |
| Yaş × km | −%0,62 [−%0,89, −%0,35] | −%0,33 [−%0,56, −%0,10] |
| Ağır hasar kaydı | −%11,60 [−%12,51, −%10,68] | −%12,46 [−%13,25, −%11,67] |
| Boyalı parça (her biri) | −%1,05 [−%1,17, −%0,92] | −%0,98 [−%1,09, −%0,88] |
| Değişen parça (her biri) | −%3,06 [−%3,33, −%2,79] | −%3,12 [−%3,35, −%2,88] |
| +100 hp güç | +%19,86 [+%13,89, +%26,15] | +%19,30 [+%6,90, +%33,12] |
| +1 litre hacim | +%7,49 [+%0,71, +%14,73] | +%5,97 [−%0,92, +%13,35] |

## 3. Fiyat tahmin modeli ve öznitelik katkısı

### 3.1 Model karşılaştırması ve emsal medyanı tabanı
Ortak 5-fold kat dışı değerlendirmede (metin dönüşümleri her kat içinde kurulur; LightGBM erken durdurması doğrulama katını izler) LightGBM (`TF-IDF+SVD`), CatBoost varyantları ve emsal tabanları aynı katlarda sınandı:

| model / taban | MAE | MedAE | RMSE | MAPE | R² (₺) |
|---|---:|---:|---:|---:|---:|
| LightGBM · TF-IDF+SVD *(servis)* | ₺109.776 | ₺75.320 | ₺176.225 | %6,49 | 0,9745 |
| CatBoost · aynı matrislerde (SVD) | ₺110.085 | ₺74.927 | ₺176.130 | %6,44 | 0,9745 |
| CatBoost · kendi metin işleyişiyle | ₺112.925 | ₺77.660 | ₺178.312 | %6,58 | 0,9739 |
| Emsal medyanı (model + yıl merdiveni) | ₺191.224 | ₺130.000 | ₺305.050 | %11,20 | 0,9235 |
| Seri + yıl medyanı tabanı | ₺203.621 | ₺142.500 | ₺308.976 | %11,65 | 0,9216 |

LightGBM ve SVD'li CatBoost pratikte berabere; CPU'da deterministik eğitim verdiği için servis modeli olarak tüm veriyle **258** ağaçta (5-fold medyanı) eğitilen LightGBM seçildi. Basamaklı emsal medyanı yalnız model ve yıl hücresinde **₺179K** MAE verirken, emsali kalmayan araçlarda tüm yıllar (**₺559K**) ve genel medyan (**₺1,10M**) basamaklarına düşer.

| basamak | ilan | pay | MAPE | MAE | R² |
|---|---:|---:|---:|---:|---:|
| model + yıl | 29.236 | %97,49 | %10,69 | ₺179K | 0,9450 |
| model (tüm yıllar) | 596 | %1,99 | %26,70 | ₺559K | 0,6082 |
| genel medyan | 156 | %0,52 | %47,38 | ₺1.095K | -0,2359 |

![Emsal medyanı ve LightGBM MAE karşılaştırması](figures/tr-01-base-vs-model.png)

### 3.2 Marka ablasyonu ve çakışmayan 5-grup LOFO
Yalnız marka verildiğinde MAPE **%8,80** iken seri ve model adıyla **%6,49** olur; üzerine marka eklemek hatayı **₺1** değiştirir (**%6,49**).

| kimlik kolonları | MAPE | MAE | R² |
|---|---:|---:|---:|
| yalnız marka | %8,80 | ₺162.812 | 0,9413 |
| seri + model | %6,49 | ₺109.775 | 0,9745 |
| marka + seri + model | %6,49 | ₺109.776 | 0,9745 |

Çakışmayan 5 grupta bir grup çıkarıldığında kat dışı RMSE ve MAPE artışları (LOFO):

- **Kilometre:** +₺55K · +2,63 puan
- **Yaş:** +₺46K · +1,50 puan
- **Hasar (13 kolon):** +₺25K · +1,24 puan
- **Araç modeli + seri:** +₺19K · +0,66 puan
- **Motor (güç + hacim):** +₺524 · -0,024 puan *(bilgisi model adında büyük ölçüde mevcut)*

![5 çakışmayan grupta LOFO hata artışı](figures/tr-07-lofo.png)

## 4. Hatalar, ölçek aralığı, isabet olasılığı ve ileri test

### 4.1 Artık profili ve büyük hatalar
Kat dışı tahminlerde log fiyat R² **0,9699**, kalibrasyon eğimi **1,0033** olarak ölçülür; yüzde medyan |artık| **%4,68** ve ±%10 içindeki ilan oranı **%80,0** düzeyindedir (ilanların **%52,6** kesimi `≤%5` bandında, **%4,0** kesimi `>%20` bandındadır). Çeyreklere inildiğinde en ucuz çeyrekte (`Q1`) yüzde medyan hata **%6,9**, en pahalı çeyrekte (`Q4`) ise ₺ hatasının payı **%38,9** (`₺171K` MAE) olur. En büyük 100 lira hatasında **73** eksik tahmin görünmesi yönlü yanlılıktan değil log-lira ölçeğinin asimetrisinden gelir (simetrik log-hata beklentisi **67,8**).

![Tahmin ve gerçek ilan fiyatları: kat dışı kalibrasyon diyagonali](figures/tr-16-pred-vs-true.png)

| \|artık\| bandı | ilan | pay |
|---|---:|---:|
| ≤ %5 | 15.775 | %52,6 |
| %5 – %10 | 8.221 | %27,4 |
| %10 – %20 | 4.784 | %16,0 |
| > %20 | 1.208 | %4,0 |

Yüzde artıklar sıfır etrafında neredeyse simetrik toplanır; kesikli ±%10 bandı ilanların **%80,0** kesimini (medyan |artık| **%4,68**) kapsar.

![OOF artık dağılımı ve ±%10 bandı](figures/tr-15-error-hist.png)

Büyük hata (`|artık| > %20`, **%4,0** · `1.208` ilan) emsal yoğunluğuna göre keskin biçimde ayrışır: emsalsiz hücrelerde **%19,0** iken 100+ emsalli hücrelerde **%2,9** düzeyine iner (genel alt gruplarda 18+ yaşta **%12,0**, F/S sınıfta **%19,1**).

![Emsali az olan modelde hata büyük: model başına medyan hata](figures/tr-17-n-vs-error.png)

| aynı model+yılda ilan | ilan | büyük hata (>%20) | fazla tahmin | düşük tahmin |
|---|---:|---:|---:|---:|
| 1 | 610 | %19,0 | %10,7 | %8,4 |
| 2–4 | 1.584 | %10,5 | %6,2 | %4,3 |
| 5–19 | 5.732 | %4,7 | %3,0 | %1,7 |
| 20–99 | 16.505 | %3,0 | %1,9 | %1,1 |
| 100+ | 5.557 | %2,9 | %2,0 | %0,9 |

*Not: Fazla/düşük tahmin ayrımı yüzde artığın asimetrik `>%20` tanımından gelir; tek başına yönlü yanlılık göstergesi değildir.*

Tahmin çeyreklerinde iki zıt eğilim görülür: yüzde medyan hata ucuzdan pahalıya neredeyse yarıya inerken (**%6,9** -> **%3,5**), ortalama TL hatası iki katından fazla büyür (**₺77K** -> **₺171K**; toplam ₺ hatasının **%38,9** payı Q4'tedir).

![Çeyreklere göre yüzde hata ve ₺ hata profilleri](figures/tr-03-quartile-error.png)

**En uç sapma örnekleri (veri doğrulaması ve nadir niş sınırları):**

| araç | yıl | km | ilan fiyatı | tahmin | artık | emsal |
|---|---:|---:|---:|---:|---:|---:|
| BMW M3 | 2009 | 182.980 | ₺5.850.000 | ₺2.547.649 | +%56,5 | 1 |
| BMW M4 | 2014 | 65.000 | ₺6.500.000 | ₺3.285.609 | +%49,5 | 1 |
| BMW M3 | 2014 | 50.000 | ₺5.999.000 | ₺2.785.950 | +%53,6 | 3 |
| AUDI A4 Sedan 2.0 TDI | 2006 | 355.000 | ₺644.000 | ₺1.790.840 | −%178,1 | 24 |
| BMW 750i Long | 2007 | 271.000 | ₺1.190.000 | ₺2.831.842 | −%138,0 | 0 |

### 4.2 Çapraz kalibreli ölçek aralığı ve ±%10 isabet olasılığı
Sabit tek pay (tüm veri eşiği `q = 0,1412`) genelde **%89,99** kapsasa da Q1'de **%81,0**, eğitim katlarında emsalsiz araçlarda **%70,7** kapsamaya düşer ve girdi eksenlerinde **18** grupta hedeften ≥5 puan sapar. Araç özelliklerine duyarlı **ölçek modeli** (tüm veri çarpanı `k = 2,0874`) aynı çapraz kalibrasyonda **%90,09** genel kapsama, **%89,9** Q1 kapsaması, **%90,3** emsalsiz kapsama ve girdi eksenlerinde **0** sapan grupla daha keskin aralık skoru (`0,3657` vs `0,4211`) verir; ilanların **%62,4** bölümünde sabit paydan dardır.

![%90 aralık kapsaması: sabit pay vs ölçek modeli](figures/tr-04-interval-coverage.png)

| çeyrek | tahmin bandı | eski tek pay (%90) | ölçek modeli (%90) |
|---|---|---:|---:|
| Q1 | < ₺1,15M | %81,0 | %89,9 |
| Q2 | ₺1,15M – ₺1,53M | %91,0 | %90,2 |
| Q3 | ₺1,53M – ₺2,26M | %93,3 | %89,6 |
| Q4 | > ₺2,26M | %94,7 | %90,7 |

Aynı iç içe `|hata| / s(x)` skorlarından türetilen ±%10 log-simetrik isabet olasılığı (`|log1p(gerçek) - log1p(tahmin)| ≤ log1p(0,10)`, standart yüzde ±%10 bandından [%80,0] daha dar bir eşiktir) her yeni ilan için `log1p(0,10) / s(x)` barajının geçmiş skorların yüzde kaçını geçtiğini sayarak çan eğrisi varsayımı olmadan hesaplanır; dönem içi OOF'ta öngörülen **%78,3** ile gerçekleşen **%78,3** üzerinde kalibredir (Brier **0,1493**, sabit tahmine kıyasla **%12,2** iyileşme).

![İsabet olasılığı güvenilirlik eğrisi: kat dışı vs ileri test](figures/tr-08-hit-reliability.png)

| güven puanı | ilan | ±%10 gerçekleşen isabet |
|---|---:|---:|
| 10’da 1 | 7 | %14,3 |
| 10’da 2 | 106 | %30,2 |
| 10’da 3 | 280 | %40,4 |
| 10’da 4 | 868 | %48,8 |
| 10’da 5 | 2.506 | %57,1 |
| 10’da 6 | 4.637 | %64,4 |
| 10’da 7 | 6.118 | %74,7 |
| 10’da 8 | 6.983 | %84,8 |
| 10’da 9 | 8.483 | %94,2 |

### 4.3 Tek ileri test ve zaman sınırı
`2026-03-21` tarihine kadarki **21.099** ilandan eğitilip ilk kez `2026-06-27` taramasında görülen **8.889** yeni ilanda test edildiğinde, aynı ilanların OOF hatasına göre MAPE **%6,60 → %6,78** (`+0,18` puan, %95 küme bootstrap [0,10, 0,26]) yükselir, ölçek kapsaması **%86,8** düzeyine iner (emsalsizde **%88,6**) ve ilan başına öngörülen ±%10 isabet olasılıklarının ortalaması **%79,1** iken gerçekleşen isabet **%75,1** ölçülür. Tek ileri test bu farkın ne kadarının eğitim kümesinin kuruluşu ve boyutundan, ne kadarının taramalar arası fiyat hareketinden geldiğini ayırmaz.

## 5. Model kararı nasıl kuruyor: SHAP

### 5.1 Kat dışı TreeSHAP ve grup payları
**29.988** ilanın tamamında, her ilan onu görmemiş kat modelinden exact TreeSHAP ile açıklandı (en büyük toplamsallık sapması `2,8e-11`). Aşağıdaki grafik ve tablo tüm grup paylarını gösteriyor: en büyük pay yaş (**%43,9**, tipik etki **%23,5**) ve motor (**%20,6**, **%12,3**) gruplarında toplanır; ardından kilometre (**%12,9**, **%7,7**), model ve seri adı (**%10,2**, **%5,5**), hasar (**%6,3**, **%3,9**) ve segment (**%4,3**, **%2,4**) gelir. Motor grubunun LOFO'da küçük kalmasına karşın SHAP'ta yüksek pay alması, bilginin model adında da bulunmasından kaynaklanır (SHAP eğitilmiş ağaçların hangi dalı kullandığını ölçer). Marka katkısı `0,00007` (`~%0,0`) ile neredeyse sıfırdır, çünkü marka zaten model ve seri adının içindedir.

![OOF SHAP grup payları](figures/tr-09-shap-groups.png)

| öznitelik grubu | ortalama \|SHAP\| (log) | pay | fiyatta tipik etki |
|---|---:|---:|---:|
| Yaş (yıl) | 0,2870 | %43,9 | %23,5 |
| Motor (hp + cc) | 0,1347 | %20,6 | %12,3 |
| Kilometre | 0,0842 | %12,9 | %7,7 |
| Araç modeli + seri | 0,0666 | %10,2 | %5,5 |
| Hasar (13 kolon) | 0,0412 | %6,3 | %3,9 |
| Segment | 0,0282 | %4,3 | %2,4 |
| Kasa tipi | 0,0070 | %1,1 | %0,4 |
| Vites | 0,0043 | %0,7 | %0,2 |
| Yakıt | 0,0009 | %0,1 | %0,1 |
| Çekiş | 0,0001 | %0,0 | %0,0 |
| Marka | 0,0001 | %0,0 | %0,0 |

### 5.2 Yön kontrolü, etkileşim ve iki modelin karşılaştırması
Arı kovanı grafiği her ilanın her özellikten aldığı log katkıyı gösterir: sıfırın sağı tahmini yukarı iter, renk ise özelliğin düzeyini (mavi düşük, kırmızı yüksek) verir; yaş ve kilometrede yüksek değerler sola, motor gücünde sağa yığılır.

![29.988 ilanın tamamında OOF SHAP arı kovanı](figures/tr-10-shap-beeswarm.png)

Bağımlılık eğrileri yön tutarlılığını doğrular (Spearman: yaş **-0,99**, kilometre **-0,96**, güç **0,89**); 0–2 yaş ile 18+ yaş arasında modelin yalnızca yaşa yazdığı fark **3,6×** iken aynı grupların medyan tahmin oranı **5,7×** olur.

![Yaş, kilometre ve güç için OOF SHAP bağımlılık eğrileri](figures/tr-18-shap-dependence.png)

`150-250 bin km` bandında kat dışı LightGBM 10 yaş altındaki araçlarda kilometreye daha belirgin ceza keser (`-0,030` vs `-0,006`); ancak bu yön ayrımı LightGBM'in pay bölüşümüne özgüdür ve son CatBoost modelinde aynı bantta işaret tersine döner.

![Aynı kilometrede farklı yaş: km'nin SHAP katkısı](figures/tr-19-shap-km-age.png)

Aynı doğrulukta çalışan tam-veri LightGBM ve CatBoost (`SVD`) modelleri pay dağılımında ayrışır (§5.1 kat dışı, aşağıdaki tablo ise son tam-veri modellerinin paylarıdır): LightGBM yaşa **%43,9**, km'ye **%12,9** verirken CatBoost yaşa **%30,9**, km'ye **%22,1** yazar. Buna karşın **yaş + km toplam katkısının** iki model arasındaki ilan bazlı korelasyonu **0,9970** ile ayrı korelasyonların üstündedir: korelasyonlu iki özellikten payın hangisine yazılacağı modele özgüdür, birleşik etki ise kararlıdır.

![LightGBM ve CatBoost SHAP grup payları karşılaştırması](figures/tr-11-shap-models.png)

| öznitelik grubu | LightGBM (final) | CatBoost (SVD) |
|---|---:|---:|
| Yaş (yıl) | %43,9 | %30,9 |
| Motor (hp + cc) | %20,8 | %17,2 |
| Kilometre | %12,9 | %22,1 |
| Araç modeli + seri | %8,8 | %13,7 |
| Hasar (13 kolon) | %6,5 | %7,6 |
| Segment | %5,2 | %7,1 |
| Kasa tipi | %1,0 | %0,4 |
| Vites | %0,7 | %0,9 |
| Yakıt | %0,1 | %0,1 |
| Çekiş | %0,0 | %0,1 |
| Marka | %0,0 | %0,0 |

### 5.3 Medyan hata örneği şelalesi
Otomatik seçilen medyan-artık örneği **520i Executive (2016, 216.000 km)** için gerçek fiyat **₺1.765.000**, kat dışı tahmin **₺1.847.627** (`|artık| %4,68`; taban `14,2993` ≈ **₺1.622.177**, tüm katkıların toplamı `+0,1301` = **×1,139** / **+%13,9**) olarak hesaplanır. Katkılar log ölçekte toplanır, fiyatta çarpımsal (`exp(phi)`) etki yapar; bu ayrıştırma nedensel değil, modelin tahmini tabandan nasıl kurduğunu gösterir.

![Medyan hata örneği için SHAP şelale dökümü](figures/tr-12-shap-waterfall.png)

| adım / öznitelik | SHAP (log) | çarpan | fiyata etki | kümülatif fiyat |
|---|---:|---:|---:|---:|
| **Taban (eğitim ortalaması)** | 14,2993 | ×1,000 | - | **₺1.622.177** |
| Araç modeli + seri | +0,0916 | ×1,096 | +₺156K (+%9,6) | ₺1.777.854 |
| Kilometre | −0,0417 | ×0,959 | −₺73K (−%4,1) | ₺1.705.241 |
| Güç (hp) | +0,0375 | ×1,038 | +₺65K (+%3,8) | ₺1.770.411 |
| Segment | +0,0201 | ×1,020 | +₺36K (+%2,0) | ₺1.806.298 |
| Kapı (boyalı) | −0,0155 | ×0,985 | −₺28K (−%1,5) | ₺1.778.547 |
| Diğer (19 kalem) | +0,0381 | ×1,039 | +₺69K (+%3,9) | ₺1.847.627 |
| **Final tahmin** | **14,4294** | **×1,139** | **+₺225K (+%13,9)** | **₺1.847.627** |

## 6. Sınırlamalar ve kaynak kod

### 6.1 Sınırlamalar
- **Kapsam:** Veri seti yalnızca TR plakalı BMW ve Audi binek ilanlarını kapsar (29.988 tekil ilan, ₺6,5M fiyat tavanı, azami 21 yaş; elektrikli araç ve SUV kategorisi hariçtir); diğer markalara genellenebilirlik ölçülmemiştir.
- **Hedef tanımı:** Model pazarlık sonrası gerçekleşen satış fiyatını değil **ilan fiyatını** tahmin eder.
- **Gözlemsel ilişkiler:** Hedonik katsayılar ve SHAP ayrıştırmaları nedensel müdahale etkisi değil, veri ve model içi ilişkileri özetler.
- **Eksik hasar bildirimleri ve gözlenmeyen özellikler:** Kaporta panellerindeki %15,3 ve ağır hasar kaydındaki %68,2 boş veya belirtilmemiş yanıt bilinçli olarak orijinal (`0`) işlenir; hasar şiddeti ile forma yansımayan opsiyonlar veya modifiyeler modele girmez.
- **Zaman sınırı:** Model zamanı özellik olarak görmez; yeni taramalar eklendikçe taze ilanlardaki hata (%6,78) ve aralık kapsaması (%86,8) izlenmeli, sapma belirginleşirse model yeniden eğitilmelidir.

### 6.2 Kaynak kod
Tüm analiz kodu, yeniden üretilebilir 5 defter ve doğrulama testleri GitHub deposunda yer alır: [car-price-prediction-pipeline](https://github.com/sadik-coban/car-price-prediction-pipeline).
