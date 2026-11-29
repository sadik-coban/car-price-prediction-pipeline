# İkinci El Araç Fiyat Analizi — Teknik Rapor

## 1. Veri ve Temizlik Protokolü

> Bu rapor 2026-01-18 – 2026-06-27 arasındaki 4 canlı taramanın tüm sayıları doğrudan analiz çıktısından (`site_data.json`) üretilmiştir. Raporun akışı sadeleştirilmiş beş defterin (`lean-notebooks`) sırasını izler.

### 1.1 Kapsam, tekilleştirme ve sızıntı kontrolü
Veri seti `cars.duckdb` içindeki **45.159** TR plakalı ham tarama satırından oluşur (plakasız veya mavi plakalı **76** ilan vergi rejimi farkı nedeniyle dışarıdadır). Her ilanın zaman-içi son görüntüsü ilan numarası üzerinden alınarak **29.988** tekil ilana inilir (**17.896** BMW, **12.092** Audi; medyan fiyat **₺1,54M**, ortalama **₺1,87M**).

Çapraz doğrulama (`5-fold CV`, tohum `42`) tekilleştirilmiş ilan tablosu üzerinde kurulduğu için birden çok taramada görülen **10.831** ilanın eski ve yeni kopyaları farklı katlara düşüp sızıntı üretemez. Toplama filtreleri üst fiyatı **₺6,5M**'da (`10` ilan tam tavanda) ve yaşı en fazla **21** yılda keser; elektrikli araç ve SUV kategorisi kapsam dışındadır.

### 1.2 Motor aralığı kuralı ve belirtilmemiş paneller
İlanların bir bölümünde motor hacmi (`7.865` ilan) ve gücü (`7.797` ilan) aralık olarak verilir. Kesin değerli aynı araç modelleri referans alındığında, hacimde gerçek değer üst sınıra yakınken (üst sınır medyan sapması **5,0 cc**, orta nokta **95,5 cc**), güçte orta nokta en yakın değeri verir (**7,0 hp** vs üst **14,0 hp**). Bu nedenle hacimde üst sınır, güçte orta nokta kuralı doğrulanmıştır.

![Motor kuralı doğrulaması: hacim üst sınır vs güç orta nokta](figures/tr-05-engine-rule.png)

Kaporta panel sorularının **%15,3** oranındaki yanıtı ve ağır hasar kaydının **%68,2** oranı satıcılar tarafından *"belirtilmemiş"* bırakılmıştır (`1.235` ilanda 13 panelin tamamı belirtilmemiş). Bilinçli karar gereği bu boşluklar modelde orijinal (`0`) olarak işlenir. Ham **117** kolonun **53** tanesi **25** model özniteliğine (`14` sayısal, `9` kategorik, `2` metin `TF-IDF+SVD`) beslenir; **63** kolon kimlik/tekrar/birlikte-boş bloklar nedeniyle elenir.

## 2. Fiyatı Ne Belirliyor: Piyasa Yapısı ve Hedonik Model

### 2.1 Hedef dönüşümü ve öznitelik bağlılığı
Ham fiyat dağılımı belirgin sağa çarpıktır (**1,62**); `log1p(fiyat)` dönüşümü çarpıklığı **0,28** seviyesine indirerek hata ağırlığını görece eşitler. Kategorik özniteliklerde `model → seri` yönlü Theil's U belirsizlik azalması **0,999** iken tersi **0,387**'dir; yani marka ve seri bilgisi model adının içindedir. Sitenin bozuk ham `G` segmenti (`215` MPV ilanı) yerine seri/model adından türetilen temiz segment kullanılır. Sayısal kolonlarda en güçlü Spearman korelasyonu yaş–kilometre arasındadır (**0,736**).

### 2.2 Yedi basamaklı hedonik R² merdiveni
Eksiksiz motor bilgisi olan **29.554** ilanda (**735** araç modeli kümesi, araç modeli bazında kümeli standart hatalarla) `log1p(fiyat)` regresyonları kimlik ve durumun ortak yapısını ayrıştırır:
- Yalnız kaba kimlik (segment, marka, yakıt, vites): kat dışı R² **0,38**
- Yalnız araç modeli adı: **0,83** · tam kimlik (+ motor + kontroller): **0,86**
- Yalnız durum (yaş, km, hasar): **0,73** · durum + motor: **0,87**
- Durum + motor + segment kontrolü: **0,93** · durum + motor + araç modeli kontrolü: **0,96**

Varyans ayrıştırmasında benzersiz durum katkısı **0,1049**, benzersiz kimlik katkısı **0,2303**, ikisinin ortak payı ise **0,6260** olarak ölçülür.

![Yedi hedonik spesifikasyonun kat dışı R² merdiveni](figures/tr-06-hedonic-ladder.png)

### 2.3 Kontrollü etkiler ve doğrusal olmayan örüntüler
Tipik araç merkezinde (`11` yaş, `181.000` km) ve **aynı araç modeli içinde** kestirilen yıllık yaş farkı **−%5,8**, 100 bin km farkı **−%14,8**, ağır hasar kaydı **−%12,5**, değişen parça **−%3,1**, boyalı parça **−%1,0** düzeyindedir. Kimlik kontrolsüz bakıldığında km etkisi zayıflar (**−%10,2**) ve `+100 hp` sınıf etkisini yutarak **+%50,1** görünür. Aynı araç modeli içinde `+100 hp` (**+%19,3**) ve `+1 litre` (**+%5,97**) çok dar değişim aralıkları nedeniyle geniştir. Esnek yıllık basamaklarda yaş farkı 5–10 yaşta **−%6,8**, 15–20 yaşta **−%4,7** olarak ölçülür; boyalı parça ilk parçada **−%2,3** ile belirgindir.

![Segment kontrolü ve araç modeli kontrolü altında hedonik etkiler](figures/tr-02-hedonic-effects.png)

## 3. Fiyat Tahmin Modeli ve Öznitelik Katkısı

### 3.1 Model karşılaştırması ve emsal medyanı tabanı
Ortak sızıntısız 5-fold kat dışı değerlendirmede LightGBM (`TF-IDF+SVD`) ile CatBoost varyantları ve galericilik tabanları aynı katlarda sınanmıştır:

| model / taban | MAE | MedAE | RMSE | MAPE | R² (₺) |
|---|---:|---:|---:|---:|---:|
| LightGBM · TF-IDF+SVD *(servis)* | ₺109.776 | ₺75.320 | ₺176.225 | %6,49 | 0,9745 |
| CatBoost · aynı matrislerde (SVD) | ₺110.085 | ₺74.927 | ₺176.130 | %6,44 | 0,9745 |
| CatBoost · kendi metin işleyişiyle | ₺112.925 | ₺77.660 | ₺178.312 | %6,58 | 0,9739 |
| Emsal medyanı (model + yıl merdiveni) | ₺191.224 | ₺130.000 | ₺305.050 | %11,20 | 0,9235 |
| Seri + yıl medyanı tabanı | ₺203.621 | ₺142.500 | ₺308.976 | %11,65 | 0,9216 |

LightGBM ve SVD'li CatBoost pratikte berabere; CPU'da deterministik eğitim nedeniyle servis modeli olarak tüm veriyle **258** ağaçta (5-fold medyanı) eğitilen LightGBM seçilmiştir. Basamaklı emsal medyanı yalnız model+yıl hücresinde **₺179K** MAE verirken, emsali kalmayan araçlarda all-years (**₺559K**) ve genel medyan (**₺1,10M**) basamaklarına düşer.

![Emsal medyanı ve LightGBM MAE karşılaştırması](figures/tr-01-base-vs-model.png)

### 3.2 Marka ablasyonu ve çakışmayan 5-grup LOFO
Yalnız marka verildiğinde MAPE **%8,80** iken seri+model ile **%6,49** olur; üzerine marka eklemek hatayı **₺1** değiştirir (**%6,49**). Çakışmayan 5 grupta bir grup çıkarıldığında kat dışı RMSE ve MAPE artışları (LOFO):

- **Kilometre:** +₺55K · +2,63 puan
- **Yaş:** +₺46K · +1,50 puan
- **Hasar (13 kolon):** +₺25K · +1,24 puan
- **Araç modeli + seri:** +₺19K · +0,66 puan
- **Motor (güç + hacim):** +₺524 · -0,024 puan *(bilgisi model adında büyük ölçüde mevcut)*

![5 çakışmayan grupta LOFO hata artışı](figures/tr-07-lofo.png)

## 4. Hatalar, Ölçek Aralığı, İsabet Olasılığı ve İleri Test

### 4.1 Artık profili ve büyük hatalar
Kat dışı tahminlerde log fiyat R² **0,9699**, kalibrasyon eğimi **1,0033** olarak ölçülür; yüzde medyan |artık| **%4,68** ve ±%10 içindeki ilan oranı **%80,0** düzeyindedir. Çeyreklere inildiğinde en ucuz çeyrekte (`Q1`) yüzde medyan hata **%7,0**, en pahalı çeyrekte (`Q4`) ise ₺ hatasının payı **%38,9** (`₺171K` MAE) olur. En büyük 100 lira hatasında **73** eksik tahmin görünmesi yönlü yanlılıktan değil log-lira ölçeğinin simetrisinden gelir (simetrik yazı-tura beklentisi **67,8**).

Büyük hata (`|artık| > %20`, **%4,0** · `1.208` ilan) emsalsiz hücrelerde **%19,0**, 18+ yaşta **%12,0** ve F/S sınıfta **%19,1** iken 100+ emsalli hücrelerde **%2,9** seviyesine düşer.

![Çeyreklere göre yüzde hata ve ₺ hata profilleri](figures/tr-03-quartile-error.png)

### 4.2 Çapraz kalibreli ölçek aralığı ve ±%10 isabet olasılığı
Eski tek pay (`q = 0,1412`) genelde **%89,99** kapsasa da Q1'de **%81,0**, emsalsizde **%70,7** kapsamaya düşüyor ve girdi eksenlerinde **18** grupta hedeften ≥5 puan sapıyordu. Araç özelliklerine duyarlı **ölçek modeli** (`k = 2,0874`) aynı çapraz kalibrasyonda **%90,09** genel kapsama, **%89,9** Q1 kapsaması, **%90,3** emsalsiz kapsama ve **0** sapan grupla daha keskin aralık skoru (`0,3657` vs `0,4211`) verir; ilanların **%62,4** bölümünde tek paydan dardır.

![90% aralık kapsaması: tek pay vs ölçek modeli](figures/tr-04-interval-coverage.png)

Aynı iç içe skorlardan türetilen ±%10 isabet olasılığı OOF'ta öngörülen **%78,3** ile gerçekleşen **%78,3** üzerinde tam kalibredir (Brier **0,1493**, sabit tahmine kıyasla **%12,2** iyileşme).

![İsabet olasılığı güvenilirlik eğrisi: kat dışı vs ileri test](figures/tr-08-hit-reliability.png)

### 4.3 Tek ileri test ve veri sınırımız (neden PSI/drift yok?)
`2026-03-21` tarihine kadarki **21.099** ilandan eğitilip ilk kez `2026-06-27` taramasında görülen **8.889** yeni ilanda test edildiğinde MAPE **%6,60 → %6,78** (`+0,18` puan, %95 küme bootstrap [0,10, 0,26]), ölçek kapsaması **%86,8** (emsalsizde **%88,5**) ve isabet olasılığı öngörü **%79,1** / gerçekleşen **%75,1** ölçülür. Taramalar düzensiz aralıklarla alınan stok dökümleri olduğu ve ilanların büyük bölümünü paylaştığı için taramalar arası ham dağılım testleri (PSI/KS/EMD) piyasa kaymasını hayatta kalma ve bileşim etkisinden ayıramaz; bu nedenle zaman sınırı yalnızca bu tek ileri test ile dürüstçe raporlanır.

## 5. Model Kararı Nasıl Kuruyor: SHAP

### 5.1 Kat dışı TreeSHAP ve grup payları
**29.988** ilanın tamamında, her ilan onu görmemiş kat modelinden exact TreeSHAP ile açıklanmıştır (en büyük toplamsallık sapması `2.8e-11`). Tahmini parçalara ayıran SHAP grup payları (% ortalama |katkı|) ve tipik fiyat etkileri:

- **Yaş:** pay **%43,9** · fiyatta tipik etki **%23,5**
- **Motor (hp + cc):** pay **%20,6** · tipik etki **%12,3** *(LOFO'da küçük kalmasının nedeni bilginin model adında da yer alması; SHAP eğitilmiş modelin o dalı nasıl kullandığını ölçer)*
- **Kilometre:** pay **%12,9** · tipik etki **%7,8**
- **Araç modeli + seri adı:** pay **%10,2** · tipik etki **%5,5**
- **Hasar (13 kolon):** pay **%6,3** · tipik etki **%3,9**
- **Segment:** pay **%4,3** · tipik etki **%2,4** · **Marka:** `0,00007` ortalama |katkı| (`~%0,0` — üç yöntem de markanın model adında taşındığını doğrular).

![OOF SHAP grup payları](figures/tr-09-shap-groups.png)

### 5.2 Yön kontrolü, etkileşim ve iki modelin karşılaştırması
Spearman yön korelasyonları beklenen işarettedir: yaş **-0,99**, kilometre **-0,96**, güç **0,89**. 0–2 yaş ile 18+ yaş arasında modelin yalnızca yaşa yazdığı fark **3,6×** iken aynı grupların medyan tahmin oranı **5,7×**'dir; `150–250 bin km` bandında LightGBM 10 yaş altında km'ye daha belirgin ceza keser (`-0,030` vs `-0,006`).

![29.988 ilanın tamamında OOF SHAP arı kovanı](figures/tr-10-shap-beeswarm.png)

Aynı doğrulukta çalışan LightGBM ve CatBoost (`SVD`) pay dağılımında ayrışır: LightGBM yaşa **%43,9**, km'ye **%12,9** verirken CatBoost yaşa **%30,9**, km'ye **%22,1** yazar. Buna karşın **yaş + km toplam katkısının** iki model arasındaki ilan bazlı korelasyonu **0,9970** ile ayrı korelasyonların üstündedir (**%54,7** birleşik pay): korelasyonlu iki özellikten payın hangisine yazılacağı modele özgüdür, birleşik etki ise kararlıdır.

![LightGBM ve CatBoost SHAP grup payları karşılaştırması](figures/tr-11-shap-models.png)

### 5.3 Medyan hata örneği şelalesi
Otomatik seçilen medyan-artık örneği **520i Executive (2016, 216.000 km)** gerçek fiyatı **₺1.765.000**, kat dışı tahmini **₺1.847.627** (`|artık| %4,68`; taban `14,2993`, katkı toplamı `+0,1301`) olarak hesaplanır.

![Medyan hata örneği için SHAP şelale dökümü](figures/tr-12-shap-waterfall.png)
