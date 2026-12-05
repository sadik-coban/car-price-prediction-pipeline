# İkinci El Araç Piyasası Analizi — Karar Notu

## 1. Özet ve Karar

**Kime:** fiyatlama ekibi ve galeri. **Karar:** tahmin modeli, fiyat önerisi aracında birincil referans olarak kullanılabilir; ancak tahmini ₺1,15M altındaki ucuz araçlarda, emsali hiç olmayan ilanlarda, yaşlı araçlarda (18 yaş ve üstü) ve üst/spor sınıfta tek başına bırakılmamalıdır. **Kazanç:** aynı model ve yıla bakan emsal medyanına kıyasla araç başına **~₺81K** daha az hata. **Sınır:** tahmin edilen **ilan fiyatıdır**, pazarlık sonrası satış fiyatı değil.

> Bu nottaki ölçüler 2026-01-18 – 2026-06-27 arasındaki 4 taramada toplanan **29.988** tekil BMW ve Audi otomobil ilanına dayanır (medyan ilan fiyatı **₺1,54M**).

## 2. Tahmin modeli ne kadar kazandırıyor?

Aynı araç modeli ve model yılının ortadaki fiyatına bakan klasik **emsal medyanı** ortalama **₺191K** yanılıyor; tahmin modeli ise **₺110K** — **%43 daha düşük hata** (araç başına **₺81K**, 100 araçlık bir stokta **~₺8M** fark). Yalnızca eğitim katlarında kendi model ve yılından emsali bulunan ilanlarda (%97,5) karşılaştırıldığında bile emsal medyanı **₺179K**, tahmin modeli **₺106K** yanılıyor (**%41** fark, araç başına **₺73K**).

Emsal bulunamadığında basit kural hızla dağılıyor: model ve yıl hücresinde ortalama hata **₺179K** iken aynı araç modelinin tüm yıllarına inildiğinde **₺559K**, tüm piyasa medyanına inildiğinde **₺1,10M** seviyesine fırlıyor. Tahmin modeli ise kilometre, yaş ve hasar farklarını da okuyarak bu açığın büyük bölümünü kapatıyor.

![Emsal medyanı ve tahmin modeli hata karşılaştırması](figures/tr-01-base-vs-model.png)

## 3. Aynı araç modelinde fiyatı ne ayırıyor?

**Aynı araç modeli içinde** (eksiksiz motor bilgisi olan 29.554 ilanda, diğer özellikler sabitken ve tipik araç — 11 yaş, 181.000 km — merkezinde) ilan fiyatındaki kontrollü farklar:

| kalem | fiyat farkı |
|---|---:|
| yaş (+1 yıl, tipik araçta) | −%5,8 |
| kilometre (+100 bin km, tipik araçta) | −%14,8 |
| ağır hasar kaydı | −%12,5 |
| değişen parça (her biri) | −%3,1 |
| boyalı parça (her biri) | −%1,0 |

Bunlar nedensel bir etki değil, piyasadaki **kontrollü ilişkilerdir**: aynı araç modelinin daha eski, daha çok km yapmış ya da hasarlı ilanları benzerlerinden bu oranlarda daha düşük istenmektedir. Boyalı parça sayısı arttıkça ilk boyalı parça fiyatı görece en çok aşağı çeker (−%2,3; −%7,0 düzeyinde beş ve daha fazla boyalı parçada parça başına ek düşüş yavaşlar), değişen parça farkı ise her parçada yaklaşık doğrusal kalır.

Marka tek başına ek bir fiyat sinyali taşımaz: serisi ve araç modeli adı bilindiğinde markanın ayrıca eklediği hata farkı neredeyse sıfırdır (₺1), çünkü marka zaten model adının içindedir.

![Segment kontrolü ve araç modeli kontrolü altında hedonik fiyat farkları](figures/tr-02-hedonic-effects.png)

## 4. Tahmine nerede tek başına güvenilmez?

İlanların **%80,0** bölümünde tahmin gerçek fiyatın **%4,68** medyan hata payıyla ±%10 bandında kalıyor; ancak risk aracın fiyat bandına ve emsal yoğunluğuna göre keskin biçimde değişiyor:

- **Yüzde hata ucuz araçta büyük:** Tahmini en ucuz çeyrekte (₺1,15M altı) ortanca hata **%6,9**, en pahalı çeyrekte (₺2,26M üstü) ise **%3,5**.
- **Lira hatası pahalı araçta büyük:** Toplam ₺ hatasının **%38,9** payı en pahalı çeyrekte toplanır (ortalama hata **₺171K**, en ucuzda **₺77K**).
- **Emsal azaldıkça ±%20 üstü sapma sıçrar:** Genel büyük sapma oranı **%4,0** iken tüm veride tek ilanlı (emsalsiz) hücrelerde **%19,0**, 18 yaş ve üstü araçlarda **%12,0**, üst/spor (F ve S) sınıflarda **%19,1** düzeyine çıkar; 100+ emsali olan araçlarda ise **%2,9** seviyesine iner.

![Tahmin çeyreklerine göre yüzde ve lira hata profilleri](figures/tr-03-quartile-error.png)

![Emsali az olan modelde hata büyük — model başına medyan hata](figures/tr-17-n-vs-error.png)

## 5. Tek sayı yerine uyarlanabilir aralık ve güven puanı

Araç değerlemede iki yönlü hata da maliyetlidir: yüksek tahmin fazla ödemeye, düşük tahmin aracın ucuza elden çıkmasına yol açar. Eski **tek pay** yaklaşımı tüm piyasaya sabit bir bant (−%13,2 / +%15,2) veriyordu; bu nedenle genel kapsaması %90 görünse de en ucuz çeyrekte **%81,0**, eğitim katlarında emsali olmayan araçlarda **%70,7** düzeyine düşüyordu.

Güncel çözüm olan **araca özel ölçek aralığı**, beklenen belirsizliğe göre bandı otomatik daraltır veya genişletir:
- Aynı dönemde tüm çeyreklerde **~%90** kapsamayı korur (en ucuz çeyrekte **%89,9**, eğitim katlarında emsalsiz ilanlarda **%90,3**).
- İlanların **%62,4** kesiminde eski tek paydan daha dar bant verir (medyan aralık genişliği **%24,7**).
- Yanında dönem içi OOF'ta kalibreli, sade okunabilen **±%10 isabet olasılığı ("10'da N")** sunar: en yüksek güven puanında (`10'da 9`) gerçekleşen isabet **%94,2**, orta puanda (`10'da 5`) ise **%57,1** düzeyindedir.

Önceki taramalarla eğitilip sonradan gelen yeni taramanın ilanlarında (8.889 ilan) sınandığında ortalama hata hafifçe yükselir (aynı ilanların OOF hatası **%6,60** → ileri testte **%6,78**) ve ölçek aralığı kapsaması **%86,8** seviyesine iner (eğitim kümesinde emsali olmayan yeni ilanlarda **%88,6**).

![%90 aralık kapsaması: eski tek pay vs uyarlanabilir ölçek aralığı](figures/tr-04-interval-coverage.png)

## 6. Ne yapmalı ve bu model neyi vermez?

### Ne yapmalı
- **Öncelikli referans olarak kullan:** Tahmin modelini emsal sayısı yüksek (20+), ortalama yaşta BMW ve Audi ilanlarında taban fiyat yerine kullanın.
- **Aralık ve "10'da N" puanıyla birlikte oku:** Ucuz, 18+ yaşlı, F/S segment veya emsalsiz araçları, özellikle aralık genişlediğinde ya da puan `10'da 5` ve altına düştüğünde uzman onayına düşürün.
- **Yeni tarama geldikçe izle ve gerekirse yenile:** Model zamanı özellik olarak görmez; yeni ilan taramaları eklendikçe taze ilanlardaki hata ve kapsama izlenmeli, sapma belirginleşirse model yenilenmelidir.

### Bu model neyi vermez
- **Satış fiyatını:** İlan fiyatını öngörür; gerçek satış pazarlıkla bunun altında gerçekleşebilir.
- **Nedenselliği:** Tablodaki katsayılar kontrollü fiyat farklarıdır; *"boya yaptır, değer şu kadar düşer"* reçetesi değildir.
- **Hasarın şiddetini ve belirtilmeyen hasarı:** Sistem parça durumunu görür ama çizik ile ağır göçüğü ayırt etmez; boş veya belirtilmemiş kalan paneller (%15,3) modele orijinal gibi görünür.
- **Paketin dışındaki donanımı ve modifiyeyi:** Model adındaki paket (M Sport, S Line vb.) okunur, serbest metindeki opsiyon veya sonradan yapılan değişiklikler forma yansımadığı sürece görülmez.
- **BMW ve Audi dışındaki markaları:** Kapsam yalnızca bu iki markadır (45.159 ham taramadan türetilen 29.988 ilan, azami ₺6,5M tavanıyla).
