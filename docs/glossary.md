# Teknik Sözlük

> English: [glossary.en.md](glossary.en.md) · ← [README](../README.md)

[Teknik rapor](../reports/technical.tr.md) ve [Karar notu](../reports/business.tr.md) boyunca geçen **28** istatistik, doğrulama, modelleme ve açıklanabilirlik teriminin kısa açıklamaları. Daha derin algoritma ve kod ayrıntıları için [Yöntem notları](method-notes.md) dosyasına bakabilirsiniz.

---

## 1. Hata & Başarı

### MAE (Ortalama Mutlak Hata)
Tüm ilanlar için `|gerçek fiyat - tahmin|` farklarının aritmetik ortalamasıdır. Ölçü birimi doğrudan TL olduğu için pratikte araç başına ortalama kaç lira yanıldığımızı gösterir; her `₺1` sapmaya eşit ağırlık verir.

- **Bu raporda:** LightGBM OOF hatası `₺109.776`; emsal medyanı tabanı `₺191.224` (araç başına `~₺81K` iyileşme).

### MedAE (Medyan Mutlak Hata)
Tüm ilanların mutlak TL hataları küçükten büyüğe sıralandığında tam ortada kalan değerdir. Pahalı veya nadir araçlardaki birkaç büyük hatadan etkilenmediği için tipik bir ilandaki sapmayı verir.

- **Bu raporda:** LightGBM OOF MedAE `₺75.320`; yani ilanların yarısında hata `₺75K` ve altındadır.

### RMSE (Kök Ortalama Kare Hata)
Hataların karesinin ortalaması alınıp karekökü hesaplanır. Küçük sapmaları görece hafif, büyük sapmaları ise çok ağır cezalandırdığı için pahalı veya nadir araçlardaki riskleri yakalamakta faydalıdır.

- **Bu raporda:** LightGBM RMSE `₺176.225`; aynı veride emsal medyanı RMSE `₺305.050`.

### MAPE (Ortalama Mutlak Yüzde Hata)
Her ilanda `|gerçek - tahmin| / gerçek` oranının ortalamasıdır. `₺800K` bir araçta `₺80K` hata `%10` iken `₺4M` araçta `%2` olduğu için farklı fiyat segmentlerini aynı yüzde ölçeğinde kıyaslamayı sağlar.

- **Bu raporda:** LightGBM OOF MAPE `%6,49`; emsal medyanı `%11,20`; ileri testte `%6,78`.

### R² (Açıklanan Varyans Oranı / Belirlilik Katsayısı)
Sadece ortalama tahmini kullanan kör bir tabana göre hata karesi toplamını yüzde kaç azalttığımızı gösterir. `0` ise model ortalama kadar, `1` ise tüm değişimi hatasız açıklar; çok kötü tabanlarda eksiye düşebilir.

- **Bu raporda:** LightGBM TL ölçeğinde `0,9745` R², log fiyat ölçeğinde `0,9699` R² verir.

### Artık / Residual (Tahmin Sapması)
Gerçek ilan fiyatı ile modelin tahmini arasındaki farktır (TL ya da yüzde). Artığın artı çıkması modelin gerçek fiyattan düşük kaldığını, eksi çıkması ise fazla tahmin ettiğini gösterir; mutlak değer (`|artık|`) yönünden bağımsız hata büyüklüğünü ölçer.

- **Bu raporda:** Medyan `|artık|` `%4,68`; ilanların `%80,0` kesiminde `|artık|` `±%10` bandı içindedir.

---

## 2. Veri & İstatistik

### Çapraz Doğrulama (5-fold CV / Cross-Validation)
Tek bir eğitim/test bölünmesine bağlı şansı ortadan kaldırmak için veri 5 katmana ayrılır. Her katman sırayla test kümesi olurken kalan 4 katman modeli ve TF-IDF dönüşümlerini sıfırdan eğitir.

- **Bu raporda:** Tekilleştirilmiş `29.988` ilan üzerinde uygulanır; aynı ilanın eski ve yeni kopyaları farklı katlara düşemez.

### Kat Dışı / OOF (Out-of-Fold)
5 katlı çapraz doğrulamada her ilanın tahmini yalnızca onu eğitimde hiç görmemiş 4 katlık modelden alınır. Tüm hata metrikleri, aralık kapsaması ve SHAP değerleri bu sızıntısız tahminler üzerinden hesaplanır.

- **Bu raporda:** Rapordaki tüm doğruluk, hata, kalibrasyon ve TreeSHAP grafikleri `29.988` ilanın OOF tahminine dayanır.

### Veri Sızıntısı (Data Leakage)
Test veya doğrulama bilgisinin eğitime karışıp model başarısını yapay biçimde yüksek göstermesidir. Örneğin aynı ilanın farklı tarihli kopyalarının hem eğitime hem teste düşmesi veya TF-IDF sözlüğünün tüm veriyle kurulması sızıntı yaratır; bu projede tekilleştirme ve kat içi dönüşümle engellenir.

- **Bu raporda:** `45.159` ham taramadan `10.831` tekrarlı ilan tekilleştirilerek CV sızıntısı önlenmiştir.

### İleri Test (Forward Test)
Geçmiş taramalarla eğitilen modeli yalnızca sonraki tarihte ilk kez görülen yeni ilanlarda sınayarak canlı ortamdaki zaman sınırını ölçer. Test kümesindeki ilanlar modele hiç gösterilmemiş taze ilanlardır.

- **Bu raporda:** `2026-03-21` öncesi `21.099` ilanla eğitilip `2026-06-27` taramasındaki `8.889` yeni ilanda MAPE `%6,78` ölçüldü.

### `log1p` Dönüşümü (Doğal Logaritma: `ln(1 + fiyat)`)
Otomobil fiyatları sağa çarpık olduğu için `₺6M` bir araçtaki `₺300K` hata ile `₺800K` bir araçtaki `₺300K` hata aynı değildir. `log1p` ölçeğinde eğitilen modeller uç pahalı araçların baskısını azaltır ve hataları görece oransal kılar.

- **Bu raporda:** Ham fiyattaki `1,62` çarpıklığı `0,28` düzeyine indirir; tahminler ters işlem (`expm1`, yani `e^x - 1`) ile tekrar TL ölçeğine döner.

### Çarpıklık (Skewness)
Dağılımın bir tarafa (burada pahalı araçlara doğru) ne kadar uzun kuyruk yaptığını ölçer. Tam simetrik bir dağılımda çarpıklık `0` kabul edilir; piyasadaki çok pahalı lüks ve spor araçlar ortalamayı medyanın üstüne çeker.

- **Bu raporda:** Ham fiyat çarpıklığı `1,62` (medyan `₺1,54M` vs ortalama `₺1,87M`); log dönüşümü sonrası `0,28`.

### Çeyrek (Q1-Q4 / Fiyat Çeyrekleri)
İlanları tahmin edilen fiyata göre küçükten büyüğe 4 eşit (`%25`) gruba ayırır. `Q1` en ucuz `%25` dilimi, `Q4` en pahalı `%25` dilimi temsil eder; yüzde hata ucuz dilimde, TL hatası pahalı dilimde büyür.

- **Bu raporda:** `Q1` (`< ₺1,15M`) `%7,0` medyan yüzde hataya sahipken `Q4` (`> ₺2,26M`) toplam TL hatasının `%38,9` payını taşır.

### Spearman Korelasyonu (Sıra Korelasyonu)
İki değişkenin doğrusal olmasa bile aynı veya ters yönde birlikte hareket etme gücünü sıralamaları (rank) üzerinden ölçer (`-1` ile `+1` arası); uç değerlerden ve eğrisel ilişkilerden etkilenmez.

- **Bu raporda:** Yaş ile kilometre arası `0,736`; SHAP yön kontrolünde yaş `-0,99`, km `-0,96`, güç `+0,89`.

### Theil's U (Belirsizlik Katsayısı)
Klasik korelasyon kategorik (metin) sütunlarda çalışmaz; Theil's U bilgi kuramı üzerinden bir kategorik özellik bilindiğinde diğerindeki belirsizliğin yüzde kaç azaldığını (`0` ile `1` arası) ölçer. İlk özellik bilindiğinde skor `1`'e yakınsa ikinci özellik neredeyse kesinleşir.

- **Bu raporda:** `model -> series` yönünde `0,999` iken tersi `0,387`: yani model adı bilindiğinde seri ve marka zaten bellidir.

### Küme Bootstrap / %95 GA (Cluster Bootstrap & %95 Güven Aralığı)
Aynı model adı içindeki ilanlar birbirine benzediği için tek tek satır çekmek yerine araç modeli kümeleri yerine koyarak `1.000` kez çekilir. `%95 GA` gerçek değerin `%95` olasılıkla içinde kaldığı bandı verir.

- **Bu raporda:** İleri testteki `+0,18` puan MAPE artışının `%95` küme bootstrap GA değeri `[0,10, 0,26]` puan.

---

## 3. Model & Özellikler

### Hedonik Regresyon (Sabit Etkili Fiyat Ayrıştırma)
Araç fiyatının yaş, kilometre, hasar ve motor özelliklerine göre nasıl farklılaştığını istatistiksel olarak ayrıştırır. Araç modeli sabit etkisi eklendiğinde yalnızca aynı modelin kendi içindeki ilanlar kıyaslanır; katsayılar nedensel reçete değil gözlemsel ilişkidir.

- **Bu raporda:** Aynı model içinde `+1` yaş `-%5,8`, `+100 bin km` `-%14,8`, ağır hasar `-%12,5` fiyat farkıyla ilişkilidir.

### LightGBM (Gradient Boosted Decision Trees)
Her yeni karar ağacını bir önceki ağaç topluluğunun yaptığı hataları düzeltmek üzere ardışık eğiten tablo verisi modelidir. Sayısal ve kategorik verilerle doğrusal olmayan etkileşimleri (ör. yaş x kilometre) doğal olarak yakalar.

- **Bu raporda:** CPU'da deterministik çalışması nedeniyle `258` ağaçla servis modeli seçilmiştir (`₺109.776` MAE, `%6,49` MAPE).

### CatBoost
Simetrik (oblivious) karar ağaçları kuran ve kategorik/metin sütunlarını doğrudan işleyebilen alternatif gradyan artırmalı ağaç modelidir. İki farklı model ailesini kıyaslayarak başarının tek bir kütüphaneye özgü olmadığını doğrulamak için kullanıldı.

- **Bu raporda:** SVD matrisleriyle CatBoost `%6,44` MAPE / `₺110.085` MAE ile LightGBM ile pratikte berabere kalır.

### `TF-IDF + SVD` (Metin Vektörleştirme ve Boyut İndirgeme)
`model` ve `series` adlarındaki serbest donanım ve model kelimelerini (`520i M Sport`, `A4 2.0 TDI S Line` gibi) ağırlıklandırıp (`TF-IDF`) az sayıda yoğun sayısal bileşene (`SVD`) sıkıştırır.

- **Bu raporda:** Her CV katında yalnızca eğitim verisiyle sıfırdan kurulur; böylece nadir donanım kelimeleri sızıntı yapmaz.

### Emsal Medyanı (Comparable-Median Baseline)
Klasik galericilik fiyatlamasını taklit ederek makine öğrenmesi yerine aynı model ve model yılındaki ilanların ortanca fiyatını alan basit kıyas tabanıdır (emsal yoksa tüm yıllara, o da yoksa piyasa geneline düşer).

- **Bu raporda:** Emsal medyanı `%11,20` MAPE / `₺191.224` MAE verirken LightGBM `%6,49` MAPE / `₺109.776` MAE ile `%43` daha az hata yapar.

### LOFO ve Ablasyon (Leave-One-Feature-Out / Çıkarım Testi)
Bir özellik grubunu (`LOFO`) veya sütunu (`ablasyon`) çıkarıp modeli yeniden eğiterek hataya gerçek katkısını ölçer; kalan sütunların çıkan bilgiyi ne kadar ikame edebildiğini ortaya çıkarır.

- **Bu raporda:** Kilometre çıkarılınca `+2,63` puan MAPE artarken, marka ablasyonu model adı zaten markayı taşıdığı için MAE'yi yalnızca `₺1` değiştirir.

---

## 4. Belirsizlik & SHAP

### Brier Skoru ve İyileşme (Brier Score & Skill Score)
Tahminin `±%10` içinde kalma olasılığı (`p`, `0-1` arası) ile gerçekleşen ikili sonucun (`y`: fiyat tahmini gerçek fiyatın `±%10` içindeyse `1`, değilse `0`) ortalama kareli hatasıdır (`mean((p - y)²)`), `0` kusursuz tahmindir. Brier iyileşmesi herkese kör ortalama olasılık söyleyen sabit tabana göre hata azalışını verir.

- **Bu raporda:** OOF Brier skoru `0,1493`; sabit `%78,3` tahmini veren tabana kıyasla `%12,2` iyileşme sağlar.

### Kalibrasyon ve Güvenilirlik Eğrisi (Reliability Curve)
Modelin tahmin ettiği fiyatın veya `"±%10 isabet"` olasılığının gerçek gözlemle birebir hizalanmasını ölçer. Güvenilirlik eğrisinde tahmin edilen olasılık yatay (`x`), gerçekleşen oran dikey (`y`) eksendedir; noktaların ideal `45` derece `y = x` köşegenine oturması verilen güven olasılıklarının abartısız ve dürüst olduğunu gösterir.

- **Bu raporda:** OOF'ta öngörülen `%78,3` ile gerçekleşen `%78,3` tam örtüşür; `10`'da `9` puanda gerçek isabet `%94,2`'dir.

### Ölçek Modeli ve Konformal Aralık (Adaptive Conformal Prediction)
Sabit marj yerine ikinci bir model, aracın özelliklerine (`x`) bakarak beklenen mutlak log hatayı `s(x)` tahmin eder (emsal arttıkça belirsizlik artamaz kısıtıyla) ve iç içe konformal kalibrasyondan çıkan güvenlik çarpanı `k` ile çarparak (yarı genişlik `= k × s(x)`) araca özel `%90` fiyat bandı kurar.

- **Bu raporda:** `k = 2,0874` ile genel `%90,09` kapsama tuttururken ilanların `%62,4` kesiminde eski tek paydan daha dar bant verir.

### Aralık Kapsaması ve Aralık Skoru (Coverage & Winkler Interval Score)
Kapsama gerçek fiyatın banda düşme yüzdesidir; ancak çok geniş bantla kolayca yükseltilebilir. Aralık skoru genişliği ve bant dışına düşen taşmaları birlikte cezalandırdığı için keskinlik ve dürüstlük dengesini ölçer (küçük olan iyidir).

- **Bu raporda:** Ölçek modeli `Q1` kapsamayı `%81,0`'dan `%89,9`'a çıkarır ve aralık skorunu `0,4211`'den `0,3657`'ye düşürür.

### `PSI / KS / EMD` (Dağılım Kayması / Drift)
İki dönem arasındaki özellik dağılımı farkını ölçen istatistiksel testlerdir. Aynı satılmamış ilanların sonraki taramalarda tekrar görünmesi saf piyasa kaymasını hayatta kalma etkisinden ayırmayı engellediğinde yanıltıcı olabilir.

- **Bu raporda:** Düzensiz ve örtüşen stok dökümleri nedeniyle ham `PSI/KS/EMD` yerine temiz tek ileri test tercih edilmiştir.

### SHAP / TreeSHAP (Arı Kovanı ve Şelale)
Oyun kuramından gelen Shapley değerlerinin ağaç modelleri için kesin algoritmasıdır. Arı kovanı tüm veri setindeki yön dağılımını, şelale ise tek bir ilanın başlangıçtan final tahmine adım adım yolculuğunu gösterir; nedensellik değil model içi bağımlılığı ölçer.

- **Bu raporda:** `29.988` ilanın tamamında OOF exact TreeSHAP hesaplandı; katkı toplamlarının model tahmininden en büyük sapması `2.8e-11` (pratik olarak sıfır).
