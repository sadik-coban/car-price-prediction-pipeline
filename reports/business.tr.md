# İkinci el araç piyasası analizi: karar notu

## 1. Özet ve karar

**Kime:** fiyatlama ekibi ve galeri. **Karar:** tahmin modeli, fiyat önerisi aracında birincil referans olarak kullanılabilir; ancak tahmini ₺1,15M altındaki ucuz araçlarda, emsali hiç olmayan ilanlarda, yaşlı araçlarda (18 yaş ve üstü) ve üst/spor sınıfta tek başına bırakılmamalıdır. **Kazanç:** aynı model ve yıla bakan emsal medyanına kıyasla araç başına **~₺81K** daha az hata. **Sınır:** tahmin edilen **ilan fiyatıdır**, pazarlık sonrası satış fiyatı değil.

> Bu nottaki ölçüler 2026-01-18 – 2026-06-27 arasındaki 4 taramada toplanan **29.988** tekil BMW ve Audi otomobil ilanına dayanır (medyan ilan fiyatı **₺1,54M**).

## 2. Tahmin modeli ne kadar kazandırıyor?

Aynı araç modeli ve model yılının ortadaki fiyatına bakan klasik **emsal medyanı** ortalama **₺191K** yanılıyor; tahmin modeli ise **₺110K**, yani **%43 daha düşük hata** (araç başına **₺81K**, 100 araçlık bir stokta **~₺8M** fark). Yalnızca eğitim katlarında kendi model ve yılından emsali bulunan ilanlarda (%97,5) karşılaştırıldığında bile emsal medyanı **₺179K**, tahmin modeli **₺106K** yanılıyor (**%41** fark, araç başına **₺73K**).

Emsal bulunamadığında basit kural hızla dağılıyor: model ve yıl hücresinde ortalama hata **₺179K** iken aynı araç modelinin tüm yıllarına inildiğinde **₺559K**, tüm piyasa medyanına inildiğinde **₺1,10M** seviyesine fırlıyor. Tahmin modeli ise kilometre, yaş ve hasar farklarını da okuyarak bu açığın büyük bölümünü kapatıyor.

![Emsal medyanı ve tahmin modeli hata karşılaştırması](figures/tr-01-base-vs-model.png)

## 3. Aynı araç modelinde fiyatı ne ayırıyor?

Motor bilgisi eksiksiz 29.554 ilanda, **aynı araç modeli içinde** ve kayıtlı diğer öznitelikler sabit tutulduğunda ilan fiyatındaki kontrollü farklar aşağıdaki gibidir (yaş ve kilometre farkları, 11 yaşında ve 181.000 km'deki tipik araç için hesaplanmıştır):

| kalem | fiyat farkı |
|---|---:|
| yaş (+1 yıl, tipik araçta) | −%5,8 |
| kilometre (+100 bin km, tipik araçta) | −%14,8 |
| ağır hasar kaydı | −%12,5 |
| değişen parça (her biri) | −%3,1 |
| boyalı parça (her biri) | −%1,0 |

Bunlar nedensel bir etki değil, piyasadaki **kontrollü ilişkilerdir**: aynı araç modelinin daha eski, daha çok km yapmış ya da hasarlı ilanları benzerlerinden bu oranlarda daha düşük istenmektedir. Boyalı parçada en büyük düşüşü ilk parça getirir (−%2,3); sonraki parçalar daha az ekler ve beş ya da daha fazla boyalı parçada toplam fark −%7,0 olur. Değişen parçada fark, parça sayısıyla yaklaşık doğrusal büyür.

Seri ve araç modeli adı bilindiğinde marka yeni bir bilgi eklemez: markayı eklemek ortalama hatayı yalnızca ₺1 değiştirir, çünkü marka zaten model adının içindedir.

![Segment kontrolü ve araç modeli kontrolü altında hedonik fiyat farkları](figures/tr-02-hedonic-effects.png)

## 4. Tahmine nerede tek başına güvenilmez?

Tüm ilanlarda medyan hata **%4,68**; ilanların **%80,0** bölümünde tahmin, ilan fiyatının ±%10 yakınında kalıyor. Risk ise aracın fiyat bandına ve emsal yoğunluğuna göre keskin biçimde değişiyor:

- **Yüzde hata ucuz araçta büyük:** Tahmini en ucuz çeyrekte (₺1,15M altı) medyan hata **%6,9**, en pahalı çeyrekte (₺2,26M üstü) ise **%3,5**.
- **TL hatası pahalı araçta büyük:** Toplam TL hatasının **%38,9** payı en pahalı çeyrekte toplanır (ortalama hata **₺171K**, en ucuzda **₺77K**).
- **Emsal azaldıkça ±%20 üstü sapma sıçrar:** Genel büyük sapma oranı **%4,0** iken tüm veride tek ilanlı (emsalsiz) hücrelerde **%19,0**, 18 yaş ve üstü araçlarda **%12,0**, üst/spor (F ve S) sınıflarda **%19,1** düzeyine çıkar; 100+ emsali olan araçlarda ise **%2,9** seviyesine iner.

![Tahmin çeyreklerine göre yüzde hata ve TL hatası profilleri](figures/tr-03-quartile-error.png)

![Emsali az olan modelde hata büyük: model başına medyan hata](figures/tr-17-n-vs-error.png)

## 5. Tek sayı yerine ölçek aralığı ve güven puanı

Araç değerlemede iki yönlü hata da maliyetlidir: yüksek tahmin fazla ödemeye, düşük tahmin aracın ucuza elden çıkmasına yol açar. **Sabit tek pay** tüm piyasaya aynı bandı (−%13,2 / +%15,2) uygular. Genel kapsamada %90'a ancak en pahalı fiyat çeyreğinde gereğinden geniş kalarak ulaşır; en ucuz çeyrekte kapsama **%81,0**, eğitim katlarında emsali olmayan araçlarda **%70,7** düzeyine düşer.

**Araca özel ölçek aralığı** bandı beklenen belirsizliğe göre daraltır veya genişletir:
- Aynı dönemde her fiyat çeyreğinde kapsamayı **~%90** düzeyinde tutar (en ucuz çeyrekte **%89,9**, eğitim katlarında emsali olmayan ilanlarda **%90,3**).
- İlanların **%62,4** bölümünde sabit tek paydan daha dar bant verir (medyan aralık genişliği **%24,7**).
- Yanında, dönem içi kat dışı (OOF) tahminlerde kalibre edilmiş bir **±%10 isabet olasılığı** verir ve bunu **"10'da N"** biçiminde bir güven puanı olarak gösterir (N, olasılık 10 ile çarpılıp aşağı yuvarlanarak bulunur; en çok 9 olur). Model her aracın ±%10 toleransını beklenen hatasıyla kıyaslar; geçmişte bu oranın altında kalan ilanların payı isabet olasılığını verir. `10'da 9` alan ilanlarda gerçekleşen isabet **%94,2**, `10'da 5` alanlarda **%57,1** düzeyindedir.

Model önceki taramalarla eğitilip sonraki taramada ilk kez görünen ilanlarda (8.889 ilan) sınandığında, bu ilanlardaki ortalama yüzde hata hafifçe yükselir (OOF'ta **%6,60**, ileri testte **%6,78**) ve ölçek aralığı kapsaması **%86,8** düzeyine iner (eğitim kümesinde emsali olmayan yeni ilanlarda **%88,6**). Bu yeni ilanlarda güven puanı da gerçekte olduğundan biraz iyimser kalır: modelin her araç için hesapladığı ±%10 isabet tahminlerinin ortalaması **%79,1** iken, gerçekte ±%10 içinde kalanların oranı **%75,1** olur. Bu yüzden yeni ilanlarda "10'da N" puanını bir miktar ihtiyatla okuyun.

![%90 aralık kapsaması: sabit tek pay ve araca özel ölçek aralığı](figures/tr-04-interval-coverage.png)

## 6. Ne yapmalı ve bu model neyi vermez?

### Ne yapmalı
- **Başlangıç fiyatı olarak kullanın:** Emsali bol (20+ emsal) BMW ve Audi stokunda elle emsal aramak yerine tahmin modelinin fiyatını esas alın.
- **Aralık ve "10'da N" puanıyla birlikte okuyun:** Ucuz, 18+ yaşlı, F/S segment veya emsalsiz araçları, özellikle aralık genişlediğinde ya da puan `10'da 5` ve altına düştüğünde uzman onayına gönderin.
- **Yeni taramalarda izleyin, gerekirse yeniden eğitin:** Model zamanı öznitelik olarak görmez; yeni taramalar geldikçe taze ilanlardaki hatayı ve kapsamayı izleyin, sapma büyürse modeli yeniden eğitin.

### Bu model neyi vermez
- **Satış fiyatını:** İlan fiyatını öngörür; gerçek satış pazarlıkla bunun altında gerçekleşebilir.
- **Nedenselliği:** Tablodaki katsayılar kontrollü fiyat farklarıdır; *"boya yaptır, değer şu kadar düşer"* reçetesi değildir.
- **Hasarın şiddetini ve belirtilmeyen hasarı:** İlan formu her parça için yalnızca durumu (orijinal, lokal boyalı, boyalı, değişen) kaydeder; o parçadaki hasarın büyüklüğü formda yer almaz. Boş veya belirtilmemiş parça yanıtları (%15,3) modelde orijinal sayılır. Ağır hasar alanı ilanların %68,2 bölümünde boş ya da belirtilmemiştir ve bu ilanlar "ağır hasar yok" diye işlenir; bu yüzden tablodaki ağır hasar farkı, alanı dolduran ilanlara dayanır.
- **Paketin dışındaki donanımı ve modifiyeyi:** Model adındaki paket (M Sport, S Line vb.) okunur, serbest metindeki opsiyon veya sonradan yapılan değişiklikler forma yansımadığı sürece görülmez.
- **BMW ve Audi dışındaki markaları:** Kapsam yalnızca TR plakalı BMW ve Audi ilanlarıdır (45.159 ham tarama satırından türetilen 29.988 tekil ilan; fiyat tavanı ₺6,5M).
