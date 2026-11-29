# Defterlerin bilinen zayıflıkları ve açık noktaları

Bu liste `notebooks/` altındaki defterler yazılırken görülen zayıflıkları toplar: yöntemin sınırları, otomatik
korunmayan yerler, sınanmadan söylenen cümleler ve gösterim eksikleri. Hiçbiri sayıları yanlış yapmaz; her biri bir
sonucun ne kadar güvenle okunabileceğini ya da bir değişikliğin fark edilmeden geçip geçemeyeceğini söyler.

- **Kapsam:** `1_data_and_cleaning`, `2_what_drives_price`, `3_price_model`, `4_errors_and_interval` ve `5_shap`.
- **Tarih:** 2026-11-24. 1. defterin maddeleri 2026-11-25'te tek tek gözden geçirildi; 3. defterin maddeleri 2026-11-25'te eklendi; 2. defterin maddeleri 2026-11-26'da gerçek veride ölçülüp gözden geçirildi; 4. ve 5. defterin maddeleri 2026-11-28'de eklendi; erken durdurmanın iyimserliği 2026-11-29'da ölçüldü (3., 4. ve 5. defterde birer madde); beş defterin nitel cümleleri 2026-11-29'da veri testlerine bağlandı; aynı gün 4. defterde gruplarda kapsamaya binom aralığı (3.4) ve açıklamalı koşumun farkına bootstrap aralığı (7) eklendi.
- **Durum:** "açık" olanlara dokunulmadı; "bilerek" bir karardır, "bilinen sınır" veriden ya da koddan çözülemeyen yerdir; yöntem eski zincirdekiyle aynı tutuldu. Yöntemi değiştiren bir düzeltme
  sayıları oynatır ve başlık sayılarının (`tests/baselines/`) yeniden kabul edilmesini gerektirir.

## Nitel cümlelerin testleri (2026-11-29)

Defterlerin başlık sayıları tek tek sayıları koruyor; tabloların okunuşunu ("çoğu", "en büyük", "aralığı sıfırı
dışlıyor", "yakın") korumuyordu. Her defterin metni artık bir veri testine bağlı: test defterin hücreleriyle aynı hesabı
yapıp cümlenin okunuşunu sınıyor. Testler `data` işaretli; hızlı kapıda değil, gerçek veri katmanında koşuyor.

| defter | test dosyası | test |
|---|---|---|
| 1 | `tests/lib/test_real_data_cleaning_sentences.py` | 15 |
| 2 | `tests/lib/test_real_data_price_drivers.py` | 16 |
| 3 | `tests/lib/test_real_data_price_model.py` | 8 |
| 4 | `tests/lib/test_real_data_interval.py` | 9 |
| 5 | `tests/lib/test_real_data_shap.py` | 8 |

Sınırları: eşikler değerler görüldükten sonra kondu; hesaplar defterden teste kopyalandı, defterde bir hücre değişirse
test kendiliğinden değişmez; grafik tarifleri, yöntem cümleleri ve verinin karar veremeyeceği yorumlar sınanmıyor (her
test dosyasının başındaki açıklama neyi kapsadığını bölüm bölüm yazıyor).

Testlerin yakaladığı ve düzeltilen cümleler (sayılar değişmedi, yalnız metin):

| defter, bölüm | eski cümle | veri | yeni cümle |
|---|---|---|---|
| 1, 4.3 | "standart araç modelleri eşleşir, niş varyantlar eşleşmez" | En büyük blok ilanların %27,5'inde boş. Araç modeli adının ilan sayısına göre: 5 ve altı %28,8, 6–20 %25,1, 21–100 %19,8, 101–500 %26,1, 500 üstü %50,3: en yaygın adlar en boş olanlar. Varyant (araç modeli × model yılı × hacim × güç) düzeyinde: en az 5 ilanlı hücrelerdeki ilanların %99,5'inin hücresi ya tümden dolu ya tümden boş; tek ilanlı hücrelerde %60,5, 100 ve üstü ilanlılarda %21,8 boş. Öteki üç blok aynı. | "Aynı araç modeli, model yılı ve motordaki ilanlar neredeyse hep birlikte dolu ya da birlikte boş; boşluk seyrek görülen varyantlarda daha sık, ama en yaygın araç modellerinde de var." Defter bunun tablosunu göstermiyor; dayanağı test. |
| 1, 4.4 | "Çoğu doğrudan bir ham kolon" | 25 özniteliğin 9'u doğrudan ham kolon; 12'si hasar özniteliği, 4'ü türetilmiş. Hasar dışındaki 13'ün 9'u doğrudan. | "Hasar dışındakilerin çoğu doğrudan bir ham kolon." |
| 2, 2.3 | "B dışında her segmentte en pahalı hücre bir performans ailesinin" (doğru, ama kırılgan) | D, E ve S'de en pahalı hücre tek bir ilan. | Cümleye "en pahalı hücrelerin bir kısmı böyle [tek ilan]" eklendi. |
| 2, 5.4 | "etki tablosunda en belirgin değişen iki terim km ve +100 hp" | Etki tablosunda +1 litre km'den çok oynuyor (11,66 → 5,97, 5,7 puan; km −10,16 → −14,83, 4,7 puan), ama farkı sıfırı içeriyor. | "bunlardan [farkı örnekleme hatasını aşanlardan] en belirgin değişen ikisi km ve +100 hp. +1 litre de kayıyor, ama farkı örnekleme hatasının içinde." |
| 2, 5.4, 5.9, Özet | "Motor terimlerinin aralıkları araç modeli kontrolünde segment kontrolündekinden geniş" | +100 hp için doğru (aralık 12,3 puandan 26,2 puana). +1 litre için değil: 14,0 ve 14,3 puan; kimlik yokken de geniş (20,9 puan). | "+100 hp'nin aralığı ... belirgin geniş ... +1 litre'nin aralığı ise üç sütunda da geniş ve iki kontrollü sütunda neredeyse aynı." 5.9 ve özet buna göre. |
| 3, 1.5 | "MAE, RMSE ve MAPE'de fark ... aralığı sıfırı dışlıyor" | Defter yalnız RMSE ve MAPE aralığını gösteriyor (MAE'ninki depo dışında hesaplandı: +250 ₺ [163, 335]). | Aralık cümlesi RMSE ve MAPE'ye daraltıldı. |
| 3, 2.2 | "Merdiven her indiğinde hata katlanıyor" | MAPE 2,5 kat, sonra 1,8 kat; MAE 3,1 kat, sonra 2,0 kat. | "hata belirgin büyüyor" |
| 3, 4.2 | plasebo aralıkları "MAPE'de çoğu ... sıfırın üstünde" | Dördünün de alt sınırı sıfırın üstünde; satıcı tipininki +0,0003. | "MAPE'de dördü de (biri sınırda)" |
| 4, 3.4 ve Özet | "s'nin görmediği eksenlerde iki kol arasında açık bir fark yok"; en kötü gruplar "rastlantı olabilir"; garanti ve takas boş ilanlar "ölçek modelinde [altta] kalmıyor"; "tek paydan ne iyi ne kötü" | Binom aralıkları eklenince (aşağıda, 4. defterin "Sonradan giderilenler" tablosu): tek payda 3 puan altta kalan 6 grubun 6'sının aralığı da altta, üçü büyük grup; ölçek modelinde 4 grubun 2'sinin. Büyük gruplarda açık 3,6–3,8 puandan 1,2–1,4 puana iniyor; garantisi boş ve sahibinden ilanlarda aralığı yine altta. | "Tek payda bu grupların hepsinin aralığı da altta ... Ölçek modelinde altta kalan gruplar daha az ve hepsi küçük; bir kısmının aralığı da altta, kalanınki ... rastlantı olabilir ... tek payın büyük açıklarını daraltıyor, ama tek payda altta olmayan birkaç küçük grupta kendisi altta." |
| 4, 6.1 ve Özet | "farkın çoğu test ilanlarının kendisinden geliyor" | 0,29 puanın 0,11'i ilanlardan, 0,18'i ileri kurulumdan. | Aşağıda, 4. defterin "Sonradan giderilenler" tablosunda. |

Doğru ama ilk bozulacak cümleler (test bunları da sınıyor): 2. defter 1.2'de değişen tamponun yaş ve km ile
korelasyonu artı ama sıfıra çok yakın (0,029 ve 0,014); 5.5'te boyalı parçanın ikinci adımdaki farkı sınırda anlamlı
(t = −2,00); 3. defter 4.2'de satıcı tipi plasebosunun MAPE aralığının alt sınırı sıfıra çok yakın (+0,0003). 2. defter
4.1'de kasa tipinin neden çıkarılmadığı cümlesi kısmen doğru: kasa tipi boş 43 araç modelinin 10'unda birden çok bilinen
kasa tipi var, 16'sında tek, 17'sinde hiç.

## 1. defter: veri ve temizlik

### Otomatik korunmayan yerler

| konu | ne | durum |
|---|---|---|
| Etiket olarak yazılan değerler | Defter kaynaklarını tarayan test (aşağıda, "Sonradan giderilenler") yalnız bir kolonla karşılaştırılan değerleri görüyor. Satır etiketi olarak yazılan değerler (`.loc["bmw"]`, `reindex(["bmw", "audi"])`) taranmıyor, çünkü hangi kolona ait oldukları koddan okunmuyor. Bugün yalnız 2. defterin marka tablosunda var; yanlış yazılırsa satır boş kalır ve defter tam sayıya çevirirken durur. | bilinen sınır |
| Kategori filtresi (1.4) | Toplama filtresinin "otomobil" kategorisi sınanamıyor: veride kategorinin kolonu yok, kasa tipi kolonu birkaç SUV gösteriyor. Defter bunu tabloda gösteriyor. | bilinen sınır |
| 4.5'in cümlesi 3. defterin sonucuna dayanıyor | 4.5 dört ham kolon için "üçü kat dışı hatayı ölçülebilir biçimde değiştirmiyor, renk küçük ama ölçülebilir bir katkı veriyor" diyor. Bu sonuç 3. defterde (4.2) hesaplanıyor; 1. defter onu hesaplamıyor, yalnız söylüyor. 3. defterin sayıları değişirse başlık sayıları (`add_*` anahtarları) durdurur, ama 1. defterin cümlesini elle güncellemek gerekir. | bilinen sınır |

### Eksik ya da açık kalanlar

| konu | ne | durum |
|---|---|---|
| "Hibrit" yakıt etiketi tutarsız (1.4) | Dönüşümde hata yok: veritabanındaki yakıt bütün satırlarda ham sayfadakiyle aynı. Tutarsızlık sitedeki etikette. 900 "Hibrit" ilanın 849'u, aynı adla "Benzin" ya da "Dizel" olarak da geçen araç modellerinde (ör. A3 35 TFSI, 520i, A6 40 TDI): aynı araç modeli, aynı model yılı, aynı güç, satıcıya göre farklı etiket. Bunlar hafif hibrit sürümler; etiket 2019 model yılından önce hiç görülmüyor, sonra payı artıyor. Yalnız 51 ilan hep "Hibrit" geçen araç modellerinde (şarj edilebilir hibritler: i8, 230e, 740e). `kb_fuel` tahmin modelinin bir özniteliği ve hedonik regresyonun bir kontrolü; "Hibrit" değerinin etkisi hibrit teknolojisinin etkisi diye okunmamalı. Düzeltilmedi: hangi ilanın gerçekten hibrit olduğu veriden çıkarılamaz, grup da küçük (ilanların %3'ü). Kalıcı çözüm veride değil: aracın kesin özelliklerini veren sabit bir araç kataloğu (`backlog/ideas.md`). | bilerek |
| Belirtilmemiş paneller ham sayfalardan sayılıyor (3) | Sayım yalnız veritabanından da yapılabilir. Ölçüldü (2026-11-25): bütün ilanlar ham sayfasıyla eşleşiyor ve veritabanından sayım birebir aynı sayıları veriyor (parça cevabı, belirtilmemiş cevap, en az bir ve 13 parçası belirtilmemiş ilan). Ham sayfalar yine de okunuyor: defter "veritabanındaki boş bayrak = sitenin belirtilmemiş cevabı" cümlesini veride gösteriyor ve 4.1 bunun üstüne kuruluyor; maliyeti birkaç saniye. Aynı eşitliği artık bir test de sınıyor ("Sonradan giderilenler"). | bilerek |

### Sonradan giderilenler

| konu | ne yapıldı |
|---|---|
| Gerekçesi olmayan dört ham kolon (4.5) | `kb_color`, `kb_seller_type`, `kb_trade_available` ve `gb_warranty_status` tahmin modeline girmiyordu ve neden girmediği kayıtlı değildi: öznitelik listesi kurulurken hiç denenmemişlerdi. Karar (2026-11-25): katkıları tahmin modelinin kendisiyle ölçülür, sonuç ne çıkarsa çıksın eklenmezler. 3. defter 4.2 bunu yapıyor: her kolon tek tek eklenir, karıştırılmış kopyası karşılaştırma olur, fark eşli bootstrap aralığıyla verilir. Sonuç: satıcı tipi, takas ve garanti kat dışı hatayı ölçülebilir biçimde değiştirmiyor; renk MAPE'yi 6,490'dan 6,449'a indiriyor (beş katın beşinde), RMSE'yi değiştirmiyor. 4.5'te sınıfın adı "gerekçe kayıtlı değil" yerine "kurala uymuyor, eklenmedi" oldu, metin sınamaya atıf yapıyor; başlık anahtarı `raw_columns_no_reason` → `raw_columns_not_added` (değer aynı, 4). Renk bilerek dışarıda: kazanç küçük, karşılığında yayındaki tahmin modelinden ayrılmak gerekir. |
| Boş bayrak = belirtilmemiş (3.3) | Defter "bir parçanın üç bayrağı birden boşsa cevap belirtilmemiş" cümlesini sayıyla gösteriyordu ama cümle bozulsa hiçbir şey durmuyordu; test yalnız ham cevaptan kurulan bayrakların veritabanıyla aynı olduğunu sınıyordu ve boş bayrağı 0 sayıyordu. Aynı teste eklendi (`tests/lib/test_real_data.py`): her parçanın üç bayrağı ya birlikte boş ya birlikte dolu, ve birlikte boş olması tam olarak "belirtilmemiş" cevabı. |
| Kolon sınıfları tablosu (4.5) | "Tahmin modelinde" satırı 53 kolonu tek tek yazıyordu. Parça bayrakları artık tek tek yazılmıyor, sayıları yazılıyor (39); satırda geri kalan 14 kolon adıyla duruyor. Sayılar aynı. |
| Başlık sayıları | 34 satır "ana sonuçlar" için fazlaydı. Satır çıkarılmadı: tablo aynı zamanda defter yeniden kurulduğunda sayıların değişmediğini denetleyen kayıt (`tests/baselines/`), çıkarılan her satır korumasız kalır. Bunun yerine her satıra hesaplandığı bölüm eklendi ve metin tablonun iki işini söylüyor. 2. defterin tablosu (39 satır) da aynı biçime geçti. Sayılar aynı. |
| Toplama filtresi sınırları (1.4) | Defter filtre ile veriyi yan yana gösteriyordu ama veri filtrenin dışına çıksa hiçbir şey durmuyordu. Gerçek veride sınandı, bütün satırlar filtrenin içinde. Test eklendi (`tests/lib/test_real_data.py`): markalar seçili markalarla aynı, fiyat her markanın kendi aralığında, kilometre ve model yılı sınırın içinde, yakıt değerleri filtredekilerle aynı (filtredeki "LPG" ilanda "LPG & Benzin"). Yakıt denetimi "elektrikli yok" cümlesini de koruyor. |
| Defterdeki değer sabitleri | Defterin bir kolonla karşılaştırdığı değerlerin ("SUV", "bmw", "audi") gözlenen değerler kaydında olduğu elle kontrol edilmişti. Artık bir test defter kaynaklarını tarıyor (`tests/notebooks/test_notebooks.py`): bir veri kolonu yalnız o kolonda görülmüş bir değerle ya da boş değerin dolgusuyla karşılaştırılabilir. "Belirtilmemiş" hasar eşlemesinin bir anahtarı; eşlemenin kayıtla iki yönlü uyumu zaten sınanıyordu (`tests/lib/test_cleaning.py`). |
| Elektrikli araç (1.4) | Defter "elektrikli ilan = 0" sayısını hesaplamıyor, çünkü "Elektrik" değeri veride hiç görülmedi ve görülmemiş bir değer koda yazılmıyor. Araştırıldı: elektrikli araçlar toplamada hiç istenmedi. Arama adresi ilk commit'ten beri yalnız dört yakıtı gönderiyor (Benzin, Dizel, Hibrit, LPG; `scraper/collection.py`, adresi `tests/scraper/test_collection.py` sınıyor). Veride sitenin iki yakıt alanında da bütün satırlarda yalnız dört değer var ve adı tam elektrikli bir araca ait seri ya da araç modeli yok. "Hibrit" şarj edilebilir hibritleri de içeriyor (i8, 230e, 740e). Toplama filtresi testi yakıt değerlerinin filtredekilerle aynı kaldığını sınıyor; elektrikli bir ilan gelirse durur. |
| Motor değeri kolonları (2.1) | "Veritabanının `*_val` kolonları aralığın orta noktası" cümlesi sınanmadan yazılmıştı. Gerçek veride sınandı ve bütün satırlarda tutuyor: iki sınır varsa orta nokta, tek sınır varsa o sınır, sınır yoksa boş. Test eklendi (`tests/lib/test_real_data.py`). Aynı yerde ikinci bir test, kuralın bir değeri yalnız sitenin hiç sınır vermediği ilanlarda boş bıraktığını sınıyor: hacim kuralı üst sınırı aldığı için yalnız alt sınırı olan bir hacim ("… cm3 ve üzeri") boş kalırdı. Site hacimde bu biçimi hiç göstermedi; gösterirse önce veritabanı kurulumu görülmemiş değer diye durur, test ondan sonraki adımı (biçim tanıtıldı ama kural uyarlanmadı) yakalar. |

## 2. defter: fiyatı ne belirliyor

İlk listedeki dokuz madde 2026-11-26'da gerçek veride ölçüldü. Yedisi defterde giderildi, kalanlar aşağıda.

### Kalan sınırlar

| konu | ne | durum |
|---|---|---|
| Hedonik katlar (5.3) | Katlar regresyona giren 29.554 ilan üzerinde kuruluyor; tahmin modelinin katları aynı fonksiyonla (`folds.make_folds`) ama 29.988 ilan üzerinde. Ölçüldü: tahmin modelinin bölmesi regresyon ilanlarına indirilip kullanılınca altı regresyonun kat dışı R²'si en çok 0,0011 değişiyor (yalnız araç modelinin adı: 0,8220 → 0,8231); üç parça 0,139 / 0,230 / 0,592 yerine 0,138 / 0,230 / 0,593. İki defter bu sayıları birbiriyle karşılaştırmıyor; bölme değiştirilmedi, defter farkı söylüyor. | bilerek |
| KMeans tohumu (4.4) | Silhouette artık bütün ilanlarda hesaplanıyor, ama KMeans tek tohumla (42) kuruluyor. Beş tohumla ölçüldü: k = 4'te skor 0,200 ile 0,263, k = 5'te 0,193 ile 0,259 arasında oynuyor; öteki k'lerde oynama 0,04'ün altında. Hepsi düşük kalıyor; vargı (belirgin küme yok) etkilenmiyor. "En iyi k" okunmamalı; defter bunu söylüyor. | bilinen sınır |
| Motor kuralının kör noktası (5.9) | Kural en az 5 ilanı olan araç modellerinde çalışıyor; daha az ilanlı araç modellerindeki 632 ilan sınanamıyor. En az ilan eşiği 3, 10 ya da 20 alınınca işaretlenen ilan sayısı (14–18) ve +100 hp'nin etkisi fiilen değişmiyor. | bilinen sınır |
| Theil's U tabanı yalnız araç modeli için (1.1) | Karıştırılmış kolonla ölçülen taban defterde yalnız bilinen kolon araç modeli iken gösteriliyor. Öteki bilinen kolonlarda da ölçüldü: seride en çok 0,023, kalanlarda en çok 0,011; okumayı değiştirmiyor. | bilinen sınır |
| Belirtilmemiş ağır hasar (5.10) | Araç modeli kontrolünde belirtilmemiş ilanlar kaydı olmayanlardan %0,82 ucuz ve aralığı sıfırı dışlıyor: fark küçük ama sıfır değil. Terim 0/1 olarak bırakıldı; tahmin modelindeki kodlama da aynı (1. defter). | bilinen sınır |

### Sonradan giderilenler

| konu | ne yapıldı |
|---|---|
| Theil's U yukarı sapıyor (1.1) | Sapma ölçüldü: araç modeli kolonu karıştırılıp (10 karıştırmanın ortalaması) U yeniden hesaplandı. Kasa tipi, çekiş, vites, yakıt, segment, marka ve seride taban 0,02–0,06; düzeltilmiş değerler ham değerlerden en çok 0,01 ayrılıyor (ör. vites 0,720 → 0,710). İlk listedeki "0,72–0,93 arası değerlerin bir kısmı bu sapma" kaygısı bu yüzden önemsiz. Tavan, kaput ve bagaj durumunda ise ham değerin büyük kısmı taban: 0,232 / 0,104 / 0,122'ye karşı 0,156 / 0,042 / 0,061. Defter tabanı üçüncü kolon olarak gösteriyor ve bu üç satırın bağ olarak okunmaması gerektiğini söylüyor. |
| Silhouette tek örneklemde (4.4) | 30 farklı 3.000 ilanlık örneklemde skor k başına ±0,01 oynuyordu. Bütün ilanlarda hesaplamak k başına 5 saniye sürüyor ("çok yavaş" doğru değildi); skor artık bütün ilanlarda hesaplanıyor, örneklem kalktı. `best_silhouette` 0,242 → 0,245 (onayınla). "0,25'in altında" eşiği metinden çıktı. |
| Ağır hasar terimi (5.1) | Yeni 5.10 bölümü terimi üç durumla (var, yok, belirtilmemiş) kuruyor. Belirtilmemiş ilanlar kaydı olmayanlardan segment kontrolünde %0,54 [−0,11, 1,20], araç modeli kontrolünde −%0,82 [−1,22, −0,42] ayrılıyor; "var"ın etkisi iki kodlamada yakın (araç modeli kontrolünde −%12,46'ya karşı −%12,98). Öteki dokuz terim en çok 0,27 puan değişiyor. Yeni başlık anahtarı `damage_unspecified_pct`. |
| Motor tutarlılık kuralı (5.9) | Oran 1,25, 1,5 ve 2 ile yinelendi (defterde tablo): çıkarılan ilan 609, 14 ve 7; +100 hp'nin etkisi üçünde de %25–26 (bütün ilanlarda %19,3). Kayma oranın seçimine bağlı değil; en uçtaki birkaç ilan yapıyor (oran 3'te tek ilan çıkınca bile %21,9). |
| Kimliksiz sütunun karşılaştırması (5.4) | Aralıkların örtüşmemesine bakan hücre kalktı. 5.5'teki fark testi artık iki adımı da sınıyor (kimlik yok − segment kontrolü, segment kontrolü − araç modeli kontrolü); iki ucun farkı 5.4'teki kimlik bileşeni tablosunda. Kimlik yok − segment kontrolü: km, ağır hasar, boyalı, değişen parça ve +100 hp anlamlı (km t = 6,56, +100 hp t = 6,64). |
| Kilometre açıklaması (5.4) | Sınandı. Araç modeli kontrolü regresyonunun kimlik bileşeni (kontrol kuklaları ve araç modelinin sabit etkisi) on terime regreslendi; km'nin katsayısı +0,053 [0,035, 0,071]: öteki terimler sabitken km'si yüksek ilanlar daha pahalı araç modellerinden. Bu katsayı iki sütunun km katsayısı farkına cebirsel olarak eşit. Defterde tablo olarak duruyor. Depo dışında ayrıca bakıldı: km artığı beşte birlik gruplarda kimlik bileşeni düzenli artıyor (−0,037'den +0,036'ya); E segmenti aynı yaş ve motorda daha çok km yapmış ve daha pahalı, C segmenti tersine. |
| Breusch–Pagan p değeri (5.5) | Hücre artık LM istatistiğini ve serbestlik derecesini yazıyor (2558, 21); p sıfıra taşınca `0` yerine "gösterilebilen en küçük sayının altında" yazıyor. |
| Log fiyat histogramı (3) | Fiyat histogramının yanına log fiyat histogramı eklendi (60 kova, eksende karşılık gelen fiyat). |

### Yazım sırasında giderilenler

| konu | ne yapıldı |
|---|---|
| Sıfır ya da eksi güç ve hacim | Eski kod boş değerlerin yanında sıfır ve eksi değerleri de regresyondan atıyordu; veride böyle bir değer yok, o dal kaldırıldı. Böyle bir değer gelirse regresyona sessizce girmesin diye gerçek veride güç ve hacmin pozitif olduğunu sınayan test eklendi (`tests/lib/test_real_data.py`). |
| Sitenin segment değeri | Metin kırpma yerine açık bir eşleme (`cleaning.raw_segment`); görülmemiş bir değerde duruyor. |
| `patsy` | Defter doğrudan import ediyor; `requirements-pipeline.txt` dosyasına eklendi. |

## 3. defter: tahmin modeli

Yöntem eski zincirdekiyle aynı; ilk yazımda eski kayıtlarla karşılaştırılabilen 318 sayının hepsi aynı çıktı. İki fark:
4.2'deki ekleme sınaması eklendi, metin bayrağı bölümü 2026-11-28'de kaldırıldı.

### Yöntem zayıflıkları

| konu | ne | durum |
|---|---|---|
| CatBoost karşılaştırması eşit koşullarda değil (2.5) | LightGBM erken durduruluyor, CatBoost sabit 500 turla eğitiliyor. Defter bunu söylüyor. Erken durdurmanın LightGBM'e kattığı iyimserlik ölçüldü ve çok küçük (aşağıda, "Sonradan giderilenler"); karşılaştırmayı bu değiştirmiyor. | bilinen sınır |
| Ekleme sınaması tek koşum (4.2) | Tek tohum, tek kat bölmesi, kolon başına tek plasebo çekilişi. Bootstrap aralığı yalnız ilanların örneklenmesini kapsıyor, tahmin modelini yeniden kurmanın oynamasını kapsamıyor. Bir kolon ile kendi plasebosu arasındaki fark ayrıca sınanmıyor. RMSE farkını birkaç pahalı araç belirliyor, aralıkları geniş. | açık |
| Plasebo hatayı büyütüyor (4.2) | Bilgisi olmayan bir kategorik kolon eklemek kat dışı hatayı biraz büyütüyor. Bu yüzden "eklenince değişmiyor" ile "plasebodan iyi" aynı şey değil: satıcı tipi, takas ve garanti hatayı düşürmüyor, ama plasebolarından kötü de değil. Defter kararı ilk ölçüye göre söylüyor. | açık |
| LOFO tek koşum (4.1) | Tek tohum. Tablonun alt yarısındaki küçük farklar plasebo farklarıyla aynı büyüklükte; sıralama olarak okunmamalı. Altı kategorik öznitelik tek tek çıkarılmıyor (2026-09-25 kararı). | açık |
| Son tahmin modelinin ağaç sayısı (5) | Katlarda seçilen ağaç sayılarının medyanı, her biri ilanların beşte dördüyle eğitilen koşumlardan geliyor; son tahmin modeli bütün ilanlarla eğitiliyor. Bu adımın kendisi ölçülemez (bütün ilanlar eğitimde). Bir basamak aşağısı ölçüldü (1.5): ağaç sayısı ilanların beşte üçüyle seçilip beşte dördüyle eğitilen koşumda kullanılınca kat dışı MAPE 6,490 → 6,497. Doğrulama hatası durma noktasının çevresinde düz: iç koşumların ağaç sayıları 134 ile 275 arasında oynuyor. | bilinen sınır |

### Otomatik korunmayan yerler

| konu | ne | durum |
|---|---|---|
| Servis dosyasıyla eşitlik | Son tahmin modelinin bugünkü servis dosyasıyla (`data/serving/serve/lightgbm_tfidf_svd.txt`) bayt bayt aynı olduğu depo dışında sınandı (2026-11-25). Depoda bunu koruyan test yok; dışa aktarım aşamasında (6. aşama) parite denetimi olarak gelecek. | açık |
| Başka makine | Sonuçlar bu makinede koşumdan koşuma birebir aynı (LightGBM 1, 4, 8 ve 16 iş parçacığında; CatBoost üç koşumda). Başka bir makinede (başka BLAS, başka işlemci) SVD kolonlarının ve dolayısıyla başlık sayılarının aynı çıkacağı sınanmadı. | açık |
| İş parçacığı cümlesi (1.3) | "İş parçacığı sayısı LightGBM'in sonucunu değiştirmiyor" cümlesini depodaki test uydurma 400 ilanda sınıyor; gerçek veride depo dışında sınandı. | bilinen sınır |
| Önbellek anahtarı | Anahtar veritabanını, lib modüllerinin metnini, paket sürümlerini ve argümanların içeriğini kapsıyor; işlemciyi ve BLAS'ı kapsamıyor. `model.py`, `cache.py`, `data.py` ya da `folds.py`'deki her değişiklik, yorum satırı bile, bütün ağır adımları yeniden koşturur (yaklaşık 12 dakika). Eski kayıtlar silinmiyor; `data/cache` elle temizlenir. | bilerek |
| Emsal tablosu (2.3) | Hücre büyüklükleri bütün ilanlarda, ilanın kendisi dahil sayılıyor; merdiven ise katların içinde çalışıyor. İki sayım aynı şeyi ölçmüyor; defter farkı söylüyor. | bilerek |

### Sonradan giderilenler

| konu | ne yapıldı |
|---|---|
| Erken durdurma puanlanan katta (1.3) | Ağaç sayısını hatası ölçülen katın kendisi seçiyor; kat dışı hatanın bu yüzden ne kadar iyimser olduğu ölçülmemişti. Ölçüldü (2026-11-29, yeni 1.5 bölümü, `lib/early_stop.py`): her katın ağaç sayısı o kata bakılmadan seçildi (öteki dört kat kendi içinde çapraz koşulur, dört sayının medyanı alınır; tahmin modeli dört katın tamamıyla, bu sayıyla ve erken durdurmasız eğitilir). Ağaç sayıları 274 258 212 212 307 yerine 250 203 222 183 224. MAPE 6,490 → 6,497 (fark +0,007 puan [0,002, 0,011]), RMSE +466 ₺ [255, 664], MAE 109.776 → 110.026 ₺, MedAE 75.320 → 75.164 ₺ (ters yönde), R² 0,9745 → 0,9743. İki koşumun log tahminleri ilan başına ortalama 0,0025 ayrılıyor (en çok 0,039; korelasyon 0,99997). Fark iki şeyi birlikte taşıyor (durma turunun dışarıdan seçilmesi, sayının daha küçük eğitim kümesinden gelmesi); ayrılmadı. Dört yeni başlık sayısı (`nested_*`). |

### Yazım sırasında giderilenler

| konu | ne yapıldı |
|---|---|
| "Tesisat" denetimi | Eski kod, bir öznitelik çıkarıldığında matrisin gerçekten değiştiğini koşum sırasında denetliyordu. Artık `model.fold_matrices` bilinmeyen bir öznitelik ya da kolon adında duruyor ve bir test, kullanılan bir kolon çıkınca hatanın büyüdüğünü sınıyor (`tests/lib/test_model.py`). |
| Aynı ilanlarda karşılaştırma (2.4) | Eski kod tahmini 0 ile 15 milyon ₺ arasına kırpıyordu; kat dışı tahminlerin hiçbiri bu aralığın dışında değil, kırpma kaldırıldı. Artık tanımı (`errors.residual_pct`) kırpmayı koruyor. |
| Plasebo permütasyonu (4.2) | İlk yazımda dört kolon aynı permütasyonla karıştırılıyordu; dört plasebo birbirinden bağımsız değildi. Her kolon artık kendi permütasyonuyla karıştırılıyor. |
| Önbelleğin veritabanı yolu | `cache.py` veritabanı yolunu kendisi tanımlıyor. Parmak izi alınan dosyanın defterlerin okuduğu dosya olduğunu bir test sınıyor (`tests/lib/test_cache.py`). |
| Metin bayrağı bölümü kaldırıldı | 3. defterin eski 5. bölümü ilanın metninde dönüşüm ya da modifiye ifadesi arayan bir regex bayrağı kuruyor ve bayraklı ilanlarda büyük hatanın daha sık olup olmadığına bakıyordu. Karar (2026-11-28, senin): bölüm tamamen kalktı. Gerekçe: bayrak sabit bir kelime listesi, isabeti hiç ölçülmedi ve kaçırdığı biçimler var ("yazılım" geçen 454 ilanın 156'sı bayraksızdı; içinde hem "yazılım vardır" hem "yazılım yok" var); sonuç ("ayrı bir ilişki ölçülmedi") bu yüzden "etki yok" ile "bayrak kötü"yü ayıramıyordu ve hiçbir kararı beslemiyordu. Kalkanlar: bölüm, `lib/text_flags.py`, testi ve altı başlık sayısı; eski 6. bölüm (son tahmin modeli) 5. bölüm oldu. Kalktığı andaki sayılar: 3.228 bayraklı ilan (başlık dahil), olasılık oranı 1,155 [0,962, 1,386]. |

## 4. defter: hatalar ve aralık

Yöntem eski zincirdekiyle aynı (`08_residuals`, `08_large_errors`, `08_conformal_coverage`, `08_forward_test`,
`10_free_text` ve `07_final_model`'in servis edilen aralık kısmı); kod `lib/interval.py`, `lib/forward.py`,
`lib/free_text.py` ve `lib/errors.py`'ye eklenen iki fonksiyonla yeniden yazıldı. İlk yazımda eski kayıtlarla
karşılaştırılan 665 sayının 623'ü aynı, 39'u bilerek hesaplanmıyor (aşağıda "çıkarılanlar"), 3'ü farklı (boş değer
grupları, aşağıda). Yeni ağır adımlar (çapraz kalibreli ölçek kolu, servis edilen ölçek modeli, ileri test, açıklamalı
koşum) önbellekten okunuyor; 3. defterin hiçbir kaydı yeniden üretilmiyor.

### Yöntem zayıflıkları

| konu | ne | durum |
|---|---|---|
| Çapraz kalibrasyon yalnız s düzeyinde (3.2) | Puanlanan katı ne s ne k görüyor; ama hataların kendisi tahmin modelinin çapraz uydurmasından geliyor ve emsal sayımı öteki dört katın tamamını kullanıyor (iç katlara göre ayrılmıyor). Her şeyin öteki dört kattan yeniden kurulduğu sızıntısız kopya eski zincirde depo dışında ölçülmüştü (kapsama 90,11; karar kaydı, 2026-11-23); bu defter onu yeniden üretmiyor. | bilinen sınır |
| Servis edilen aralığın güvencesi yok (5) | Servis edilen merkez (son tahmin modeli) ve s bütün ilanlarla, k ve skorlar kat modellerinin hatalarıyla kuruluyor. Bu karışık kurulumun sonlu örneklem güvencesi yok; %90 "yaklaşık". Defter bunu söylüyor. | bilerek |
| Seçim sonuçtan sonra (3.2) | Ölçek modelinin yöntemi, ayarları, monotonluk kısıtı, alt sınırı ve ±%10 toleransı sonuçlar görüldükten sonra kondu; arama yapılmadı ama bağımsız test de kalmadı. Tek tohum: aynı aracın payının tohumdan tohuma ne kadar oynadığı bu defterde ölçülmedi (karar kaydındaki ölçüm: medyan %2,5). | bilerek (2026-11-23 kararı) |
| Gruplarda kapsamanın aralığı (3.4) | Her grubun kapsamasına Wilson aralığı eşlik ediyor; düzeyi bir eksen türünün bütün gruplarının aralıkları birlikte %95 tutacak şekilde (Bonferroni). Aralık ilanları bağımsız sayıyor (aynı araç modelinin ilanları tam bağımsız değil) ve payın öteki katlardan kurulmasının oynamasını içermiyor. Bonferroni ihtiyatlı: küçük gruplardaki gerçek bir açığı "rastlantı olabilir" diye bırakabilir (302 ilanlı grupta aralık yaklaşık ±6 puan). 5 puan, 3 puan ve en az 200 ilan eşikleri eski zincirden. | bilinen sınır |
| Girdi eksenlerinde düzelme kısmen tasarım gereği (3.4) | s bu eksenlerin bilgisini görüyor; bu eksenlerde hedefe yakın kapsama, ölçek modelinin işe yaradığının bağımsız kanıtı değil. Bağımsız eksenler görülmeyen eksenler; orada ölçek modeli tek payın büyük gruplardaki açığını daraltıyor ama kapatmıyor, iki küçük grupta da kendisi altta ("Sonradan giderilenler"). | bilinen sınır |
| Seviye kayması varsayımı (3.7) | Bütün fiyatları aynı oranda kaydırıyor; gerçek bir kayma araç türüne göre farklı olabilir. Tablo yalnız "dar aralık önce eskir" cümlesinin dayanağı; kaymanın ne kadar olacağını söylemiyor. | bilinen sınır |
| Büyük hata kırılımları birbirinden ayrılmıyor (2.2, 2.3) | Emsal, yaş, segment ve fiyat düzeyi birlikte değişiyor. 2.3'teki "emsal kovası içinde" tablosu kaba (beş kova) ve F/S grupları küçük (64, 148, 232 ilan). Eski zincirin denetiminde emsal kontrollü olasılık oranları F/S için 1,19 [0,87–1,63], yaş için 1,30 çıkmıştı (`backlog/ideas.md`, 2026-11-23); bu defter çok değişkenli bir model kurmuyor, yalnız "ayrılmadı" diyor. | açık |
| İleri test tek kurulum (6) | Tek bir zaman farkı, tek eğitim kümesi. MAPE aralığı (araç modeline göre küme bootstrap'i) yalnız test ilanlarının örneklenmesini kapsıyor, tahmin modelini yeniden kurmanın oynamasını kapsamıyor. İleri kuruluma özgü fark (aynı ilanlarda +0,18 puan [0,10, 0,26]) iki şeyi birlikte taşıyor: son taramanın ilanlarının eğitimde olmaması (daha az, daha eski veri) ve taramalar arası fiyat değişimi; tek test bunları ayıramıyor. Farklı `ad_id` ile yeniden yayımlanan aynı araç eğitimde eski fiyatıyla bulunabilir (1. defter, 1.5); etkisi ölçülmedi. | bilinen sınır |
| İleri testte isabet olasılığı iyimser (6.3) | Ortalama öngörü gerçekleşenden yaklaşık 4 puan yüksek; düzeltilmedi (test ilanlarına bakıp düzeltmek ayar olurdu). | bilerek (2026-11-23 kararı) |
| Açıklamalı koşum (7) | Tek koşum, tek tohum; kazanç küçük ve beş katta aynı yönde. Farkın eşli bootstrap aralığı var (2026-11-29, "Sonradan giderilenler"), ama yalnız ilanların örneklenmesini sayıyor: başka tohum ya da başka katlarla yeniden kurmanın oynaması içinde değil. Aynı açıklamayla yeniden yayımlanan ilanlar katlar arasına düşerse metin kolu ikizini tanıyabilir; eski denetimde kazancın yaklaşık %11'i buradan geliyordu (`backlog/ideas.md`, 2026-11-23); bu defterde ölçülmedi, yalnız söyleniyor. Açıklama fiyatı da yazabilir; ölçülen fark bunu da içerir. | bilinen sınır |
| İşlenmiş örnekler (5) | Dört örnek tek bir seçim kuralına bağlı (en az 100 ilanlı hücrelerde tahmini en yüksek ilan). "Görülmemiş kategori" örneği yakıt kolonuna kasa tipinin adını yazıyor; yapay bir girdi, yalnız −1 kodunun yolunu gösteriyor. | bilerek |

### Otomatik korunmayan yerler

| konu | ne | durum |
|---|---|---|
| Nitel cümleler | Bir veri testi (`tests/lib/test_real_data_interval.py`, 2026-11-29) metnin nitel cümlelerinin çoğunu, defterle aynı hesaplarla sınıyor: hata bantları ve iki yönün sayımı, çeyreklerde yüzde ve ₺ hata, kalibrasyon doğrusu; büyük hatanın emsal, yaş ve segmentle değişimi, kesim oranında 18'de sıçrama olmaması, hücre kovaları içinde yaşlı araçların ve F/S'nin oranı, en büyük 100 ₺ hatası ve simetrik karşılaştırma, motor kuralı; iki kolun çeyreklerde, emsal kovalarında, gruplarda ve araç türlerinde kapsaması, en uzak ve en kötü gruplar, payın dağılımı, s'nin emsale bağlılığı, fiyat kayması; isabet olasılığının dilimleri ve "10'da N"; işlenmiş örnekler; ileri testte hata, kapsama, beşte birler ve isabet; açıklamalı koşum; erken durdurmanın aralığa etkisi (3.8). Sınanmayanlar: grafiklerin tarifleri (altıgen grafikler, araç modeli noktaları), "büyük hata orta yaşlardan sonra hızlanıyor", 3.4'te tek payın hangi grupta geniş hangi grupta dar olduğunun tek tek listesi, 3.6'da aralığın bin ₺ olarak kayması. Testteki eşikler değerler görüldükten sonra kondu. | bilinen sınır |
| Eski kayıtlarla karşılaştırma | 665 sayının karşılaştırması depo dışında yapıldı; depoda eski sayıları koruyan test yok (plan gereği). Koruma bundan sonra başlık sayıları. | bilerek |
| Başka makine | Yeni ağır adımlar bu makinede iki ayrı süreçte bit bit aynı çıktı ve önbellek kaydıyla aynı. Başka işlemcide ya da BLAS'ta aynı çıkacakları sınanmadı (3. defterle aynı durum). | açık |
| Ölçek modelinin iş parçacığı | Ölçek modeli her ağaçta ilanların %80'ini çekiyor; iş parçacığı sayısının sonucu değiştirmediği uydurma ilanlarda sınanıyor (`tests/lib/test_interval.py`), gerçek veride sınanmadı. | bilinen sınır |
| İl gruplaması (3.4) | `location` kolonunun "ilçe, il" biçimine dayanıyor. Biçimi gerçek veride bir test sınıyor (`tests/lib/test_real_data_errors.py`); kolon gözlenen değerler kaydında yok. | bilinen sınır |
| Emsal tablosu: yaş ve model yılı (5) | Servis edilen emsal (araç modeli, yaş) ile aranıyor, defter (araç modeli, model yılı) ile sayıyor. Bugün bütün ilanlar 2026 taramalarından geldiği için aynı hücreler; bir test sınıyor (`tests/lib/test_interval.py`). Başka bir yılın taraması gelirse test durur. | bilinen sınır |

### Sonradan giderilenler

| konu | ne yapıldı |
|---|---|
| Aralık iyimser hatalarla mı kalibre (3) | k ve tek pay, durma turunu puanlanan katın seçtiği temel koşumun hatalarından geliyor; aralığın bu yüzden ne kadar dar kalibre edildiği ölçülmemişti. Ölçüldü (2026-11-29, yeni 3.8 bölümü): iki kol, ağaç sayısı kata bakılmadan seçilen koşumun (3. defter, 1.5) hatalarıyla baştan kuruldu. q 0,14125 → 0,14134; k 2,0874 → 2,0859; kapsama tek payda 89,99 → 90,01, ölçek modelinde 90,09 → 90,12; ölçek modelinin genişlik medyanı %24,69 → %24,70. Bugünkü paylar o koşumun tahminlerinin etrafına konunca kapsama 89,97 ve 90,06. İsabet olasılığında öngörülen / gerçekleşen 78,35 / 78,27 yerine 78,32 / 78,33 (depo dışında). Kalibrasyon ölçülebilir biçimde etkilenmiyor. Üç yeni başlık sayısı. |
| Gruplarda kapsama, çoklu karşılaştırma (3.4) | 42 girdi ve 34 görülmeyen grubun kapsaması tek bir sayıydı; "en kötü grup" 34 grup arasından seçiliyor, metin "rastlantı olabilir" diyor ama sayısal bir eşik vermiyordu. Her gruba Wilson aralığı eklendi (2026-11-29; `proportion_confint`, Bonferroni düzeyiyle), özet tablosu aralığı da dışarıda kalan grupları sayıyor ve görülmeyen eksenlerin altta kalan grupları aralıklarıyla ayrı bir tabloda. Sonuç okumayı değiştirdi. Girdi eksenleri: tek payda 5 puan sapan 18 grubun 18'inin aralığı hedefi dışlıyor (kaç puan olursa olsun dışlayan 34 / 42); ölçek modelinde 0. Görülmeyen eksenler: tek payda 3 puan altta kalan 6 grubun 6'sının aralığı da altta, üçü büyük (sahibinden 9.727 ilan 86,4; garanti boş 6.618 ilan 86,2; takas boş 5.730 ilan 86,4). Ölçek modelinde 4 grubun 2'sinin aralığı altta (ilk sahip: evet 84,4 [76,7, 89,9]; kırmızı 85,5 [80,8, 89,2]; genel 90,09), öteki ikisininki genel kapsamayı içeriyor (gümüş gri, hasar kaydı 100 bin ₺ üstü). Büyük üç grupta ölçek modelinin kapsaması 88,7, 88,7 ve 88,9: açık üçte bire yakın iniyor, ama sahibinden ve garantisi boş ilanlarda aralığı yine altta. İlk sahip ve kırmızı tek payda altta değil (87,1 ve 89,5; aralıkları genel kapsamayı içeriyor). Metnin "iki kol arasında açık bir fark yok", "rastlantı olabilir" ve "ne iyi ne kötü" cümleleri buna göre yeniden yazıldı; dört yeni başlık sayısı. |
| Açıklamalı koşumun farkına aralık (7) | Fark tek bir sayıydı. Eşli bootstrap eklendi (2026-11-29; `model.paired_bootstrap`, 2.000 çekiliş, tohum 42): MAPE farkı −0,077 puan [−0,110, −0,045], sıfırı dışlıyor; RMSE farkı −1.117 ₺ [−2.700, +373], sıfırı içeriyor. Araç modeline göre küme bootstrap'i (6.1'deki yöntem) depo dışında denendi ve neredeyse aynı aralığı verdi (MAPE [−0,112, −0,040]; MAE [−1.696, −243] ₺); defterde yok. Metin ve özet buna göre: "MAPE'deki kazanç küçük ama örnekleme oynamasını aşıyor, RMSE'deki aşmıyor". Üç yeni başlık sayısı. İkiz ilan ve tek tohum sınırları duruyor (yukarıda). |
| İleri testte farkın kaynağı (6.1) | Metin ve özet "farkın çoğu test ilanlarının kendisinden geliyor" diyordu. Sayılar tersini gösteriyor: ileri testin MAPE'si ile bütün ilanların kat dışı MAPE'si arasındaki 0,29 puanın (6,78 − 6,49) 0,11'i aynı ilanların kat dışı hatasından (6,60), 0,18'i ileri kuruluma özgü. Yeni veri testi yakaladı (2026-11-29); iki cümle düzeltildi: "bir kısmı o ilanların kendisinden, daha büyük kısmı ileri kurulumdan". Sayılar değişmedi. |

### Yazım sırasında giderilenler ve çıkarılanlar

| konu | ne yapıldı |
|---|---|
| Boş değerler grup dışı kalıyordu (3.4) | Eski kodda görülmeyen eksenler `astype(str)` ile gruplanıyordu; bu pandas sürümünde boş değer NaN kalıyor ve hiçbir gruba girmiyor, yani garantisi boş 6.618 ve takası boş 5.730 ilan sessizce dışarıdaydı. Artık boş değer kendi grubu (`missing`). Görülmeyen grup sayısı 32 → 34; tek payda kendi kapsamasının 3 puan altında kalan grup 4 → 6 (yeni ikisi garanti ve takas boş), ölçek modelinde 4 → 4. Eski yolla yeniden sayınca 32 / 4 / 4 birebir çıkıyor. |
| %20 tanımının asimetrisi (1.2, 2.1) | "768 fazla / 440 eksik" tek başına tahmin modelinin fazla tahmine eğilimli olduğu gibi okunuyordu (`backlog/ideas.md`, 2026-11-23). Defter tanımın asimetrisini açıklıyor ve yönü eşit tutan 1,2 kat sayımını yanına koyuyor (768 / 812). |
| ₺ sapmanın işareti (1.3) | Eski kod sapmayı tahmin − gerçek, artığı gerçek − tahmin diye tanımlıyordu; "ortalama yanlılık −₺12K…−₺3K" cümlesinde işaret karışıyordu. Defterde tek işaret var: ₺ artık = gerçek − tahmin, yüzde artıkla aynı yönde. Sayılar aynı, işaret ters. |
| İleri test "zaman etkisi" okuması (6.1) | 6,78'e karşı 6,49 zaman etkisi diye okunuyordu. Defter aynı test ilanlarının kat dışı MAPE'sini (6,60) ve ilan başına farkın küme bootstrap aralığını (+0,18 [0,10, 0,26]) yan yana veriyor; aralığın neyi kapsadığını yazıyor. |
| F/S ve yaş "ayrı etken" okuması (2.3) | Defter emsal kovası içinde oranları gösteriyor ve "F/S ayrı etken", "yaş tek başına büyütüyor" okumalarını açıkça dışlıyor. |
| "Payının 44 katı" (2.4) | Kat sayısı verilmiyor; segmenti adından çözülen ilanların payı hem bütün ilanlarda hem en pahalı çeyrekte yazdırılıyor ve metin oranın tabana göre değiştiğini söylüyor. |
| Serbest metin ifadeleri (7) | "Ön kayıtlı" ve "yeniden konan ilanlar iki kolu eşit etkiler" cümleleri yok (`backlog/ideas.md`, 2026-11-23); ikiz ilan etkisi ölçülmemiş bir sınır olarak yazılıyor. Kat kat fark tablosu eklendi. |
| % hata için taban ve tavan | Eski `08_residuals` yüzde hatanın paydasını 10 bin ₺'de, sonucu %500'de kesiyordu. En düşük fiyat 345 bin ₺, en büyük mutlak artık %178; ikisi de hiç bağlamıyordu, kaldırıldı. Tanım `errors.residual_pct`. |
| Kısmi bağımlılık (3.5) | Eski kod s'yi alt sınırsız okuyordu; defter servis edilen s gibi alt sınırda kırpılmış hâlini kullanıyor. Sınır bağlamıyor, sayılar aynı. |
| Çalışma sırasında durma denetimleri | Eski kodun `assert` ve "örnekler değişti" denetimleri: `interval.conformal_quantile` artık `ValueError` veriyor; (araç modeli, yaş) = (araç modeli, model yılı) denetimi ve "test ilanları ilan tablosunda aynı fiyatla" denetimi test oldu (`tests/lib/test_interval.py`, `tests/lib/test_forward.py`). Defterde tek `raise` kaldı: "görülmemiş kategori" örneğinin yakıt değeri veride görülmüşse. |
| İleri testte çeyrek başına ölçek kolu (6.2) | Eski kayıt çeyrek başına yalnız tek pay ve bant kollarını veriyordu; defter ölçek kolunu da ekliyor (yeni sayı, eski kayıtta karşılığı yok). |
| Çıkarılanlar | Bant başına q (Mondrian) kolu ve kabul aralığı (sahibin kararı); son taramanın ilanlarında kapsama (tarama, yani dönem gruplaması); `08_large_errors`'ın elle seçilmiş üç örnek ilanı (anahtarları gözlenen değerler kaydında olmayan araç modeli adları, notları ilan metni okunarak yazılmıştı); model başına medyan fiyat (yalnız site figürünü besliyordu). Karşılaştırmadaki 39 "hesaplanmıyor" bunlar. |

## 5. defter: SHAP

Yöntem eski zincirdekiyle aynı (`shap/02_oof_shap`, `shap/03_what_sets_price`, `shap/04_variants`,
`shap/06_one_listing`); kod `lib/shap_tools.py` (ağır hesap: kat dışı SHAP ve üç son tahmin modelinin SHAP'i) ve
`lib/shap_summary.py` (gruplar, özetler, iki grafik) ile yeniden yazıldı. İkisi ayrı modül: bir grafikte ya da özette
yapılan değişiklik ağır kayıtları geçersiz kılmasın diye. İlk yazımda eski kayıtlarla karşılaştırılan 465 sayının 316'sı
aynı, 149'u bilerek hesaplanmıyor (aşağıda "çıkarılanlar"), farklı çıkan yok. Aynı çıkanların 13'ü eski örnek ilana
ait; defter başka bir kuralla başka bir ilanı gösterdiği için bunlar depo dışında eski kuralla yeniden üretilerek
karşılaştırıldı.

### Yöntem zayıflıkları

| konu | ne | durum |
|---|---|---|
| Kendi metin işleyişli CatBoost'un SHAP'i (5.2) | Bu tahmin modelinde kategorik ve metin kolonlarının katkıları kendi kolonlarını izlemiyor: dokuz kategorik kalemin hiçbirinin katkısı kendi kolonunun değerleriyle açıklanmıyor (en çok 0,11), "seri adı" diye etiketlenen katkıyı en çok kaput durumu açıklıyor (0,92). Ayrıca aynı eğitim ayrı süreçlerde iki ayrı atıf veriyor, tahminler bit bit aynı kalırken (13 süreçte iki durum da görüldü; tek iş parçacığında eğitim ve `PYTHONHASHSEED` durumu sabitlemiyor; depo dışında ölçüldü). Sayısal kalemler iki durumda da kendi kolonlarını izliyor ve ortalama \|katkıları\| dört haneye kadar aynı. Defter bu tahmin modelinden yalnız yaş, km ve motoru kullanıyor, paylarını vermiyor; başlık sayılarında bu tahmin modelinin hiçbir sayısı yok. Eski raporun bu sütunu (kasa tipi %2,9, marka %1,1, segment %0,1, ad %16,7, hasar %5,5) bu etiketlerle kurulmuştu. Nedeni CatBoost'un (1.2.10) içinde; bulunmadı. | bilinen sınır |
| Önbellekteki durum | Kendi metin işleyişli CatBoost'un kaydı iki durumdan hangisinde yazıldıysa o okunuyor. Kayıt geçersiz olunca (kod, veri ya da paket değişince) öteki duruma düşebilir: 5.2'deki tablonun o sütunu ve 5.4'teki satırı son hanelerde oynar. Metin iki durumda da doğru; başlık sayıları etkilenmez. | bilinen sınır |
| Ağaç yolu kipi (1.1) | Katkılar `tree_path_dependent` kipinde: bir özniteliğin "bilinmemesi" ağacın eğitim ilanlarını dallara bölüş oranıyla tanımlı. Birlikte değişen özniteliklerde (yaş ile km, ad ile segment, güç ile ad) paylar bu tanıma ve ağacın yapısına bağlı. Ayrı bir arka plan verisiyle (`interventional`) hesap yapılmadı. | açık |
| Yaş ile km'nin ayrı payları (3, 4) | 5.4 payın yaş ile km arasındaki bölüşümünün tahmin modeline bağlı olduğunu gösteriyor (ilk km adımı LightGBM'de 8,7, CatBoost'ta 17,6; aynı km bandında yaşa göre işaret CatBoost'ta ters; toplamın ilan başına korelasyonu 0,997, ayrı ayrı 0,987 ve 0,963). Defter yine de yaşı ve km'yi ayrı satırlarda gösteriyor ve başlık sayılarında ikisinin ayrı payları var; metin her yerde bunun bu tahmin modelinin bölüşümü olduğunu söylüyor. | bilerek |
| Tek koşum, aralık yok | Her tahmin modeli tek tohumla, bir kez eğitiliyor; payların, Spearman'ların ve km adımlarının bir güven aralığı yok. Kattan kata oynama (3.4) kaba bir gösterge. | açık |
| Erken durdurma açıklanan katta (1.2) | Kat modellerinin ağaç sayısını açıkladıkları katın kendisi seçiyor (3. defter, 1.3); açıklanan tahmin modeli o katın fiyatlarını durma turu üzerinden görmüş oluyor. Depo dışında ölçüldü (2026-11-29): kat modelleri ağaç sayısı kata bakılmadan seçilerek (3. defter, 1.5) yeniden kurulup açıklandı. Kalemlerin payı en çok 0,07 puan oynuyor (yaş 41,23 → 41,30, güç 19,02 → 19,08, km 12,10 → 12,07); ortalama \|yaş + km\| 0,34134 → 0,34132; ilk altı kalemin ilan başına katkıları iki kurulumda 0,999 ve üstü korelasyonlu. Defter bunu hesaplamıyor. | bilinen sınır |
| CatBoost'ların kat dışı SHAP'i yok (5.1) | `model.oof_catboost` kat modellerini döndürmüyor ve `model.py`'ye dokunulmadı; üç tahmin modeli son hâlleriyle karşılaştırılıyor. Son LightGBM ile kat dışı LightGBM arasındaki en büyük pay farkı 1,36 puan; CatBoost'ta aynı fark ölçülmedi. | bilinen sınır |
| "Kendi kolonunu izleme" ölçüsü (5.2) | Katkının kendi kolonunun değerleriyle açıklanan varyans payı (eta kare; sayısal kolonlar 20 dilimde) sezgisel bir ölçü. Katkısı çok küçük kalemlerde (marka, çekiş, tampon) ve bilgisini paylaşan kalemlerde (hacim) düşük çıkması beklenen; araç modeli adı sınanamıyor. Veri testindeki eşikler (0,5; 0,2; 0,8) değerler görüldükten sonra kondu. | açık |
| Aynı matrisli CatBoost'un kategorik katkıları | Kendi kolonlarını izliyorlar (kategoriklerde 0,64–0,99), ama CatBoost'un kategorik kombinasyonlarının (CTR) katkısını tek tek kolonlara nasıl dağıttığı bu ölçünün ötesinde sınanmadı. | açık |
| Eski zincirin sınırları (4.2, 4.4) | 0–2 ve 18+ yaş, güç bantları, km pencereleri, 150–250 bin km bandı ve 10 yaş sınırı eski zincirden; aranmadı. Km adımları pencerelere bağlı. | bilerek |
| Tek örnek ilan (2) | Kural \|artığın\| alt medyanı. ₺ hatasına göre bir kural başka bir ilan seçerdi (eski kural 118i'yi seçiyordu; aşağıda). Bir ilanın dökümü yalnız örnek. | bilerek |

### Otomatik korunmayan yerler

| konu | ne | durum |
|---|---|---|
| Nitel cümleler | Bir veri testi (`tests/lib/test_real_data_shap.py`) metnin nitel cümlelerini sınıyor: bit bit eşitlik ve toplanabilirlik, son LightGBM'in taban değeri, örnek ilanda yaşın ilk dokuzda olmaması ve ₺ hatasının yeri, yön işaretleri, güç bantlarının artması, km adımlarının biçimi, yaşın V biçimi, tek bölmenin yaş olması, aynı km bandında işaretin LightGBM ile CatBoost'larda ters olması, toplamın korelasyonunun ayrı ayrı korelasyonlardan yüksek olması ve kendi metin işleyişli CatBoost'un etiket sorunu. 2026-11-29'da eklendi: en büyük dört kalem, hasar kalemlerinden en büyüklerinin kaput ve ağır hasar olması, grupların sırası ve fiyatta tipik etkinin aynı sırayı izlemesi, hasar, kasa tipi, vites ve yakıtta aşağı itenin yarının çok altında olması, yaş + km'nin payı; katlar arasında km ile adın ve çekiş ile markanın tek katta yer değiştirmesi, o katta segmentin payının en küçük olması; üç tahmin modelinin taban değerlerinin ve kat dışı MAPE'lerinin yakınlığı, son LightGBM ile kat dışı payların yakınlığı, CatBoost'un bölüşümü ve ilk üç grubun aynı olması. Hepsi ilk koşuda tuttu; metin değişmedi. Sınanmayanlar: arı kovanı ve bağımlılık grafiklerinin tarifleri. Eşikler değerler görüldükten sonra kondu. | bilinen sınır |
| İki atıf durumu | Kendi metin işleyişli CatBoost'un iki durum arasında gidip gelmesi bir testle sınanamıyor (hangi durumun geleceği rastgele). Yalnız docstring ve bu not söylüyor. | bilinen sınır |
| shap kütüphanesiyle eşitlik | `TreeExplainer` ile kendi TreeSHAP'in aynı sayıları verdiği uydurma ilanlarda sınanıyor (erken durdurulmuş bir LightGBM kat modeli; 50 turluk, metin kolonsuz bir CatBoost). Gerçek kat modellerinde ve metin kolonlu CatBoost'ta sınanmadı. `shap` yalnız testlerde import ediliyor; önbellek anahtarının paket listesinde yok, lib onu kullanmadığı için gerek de yok. | bilinen sınır |
| Eski kayıtlarla karşılaştırma | 465 sayının karşılaştırması depo dışında yapıldı; depoda eski sayıları koruyan test yok (plan gereği). | bilerek |
| Başka makine | Yeni ağır adımlar bu makinede iki ayrı süreçte bit bit aynı (kendi metin işleyişli CatBoost'un kategorik ve metin kalemleri dışında). Başka işlemcide ya da BLAS'ta sınanmadı. | açık |

### Yazım sırasında giderilenler ve çıkarılanlar

| konu | ne yapıldı |
|---|---|
| Örnek ilanın kuralı (2) | Eski kural (\|₺ hatası\| medyana en yakın ilan) raporda yazmıyordu ve eşitliği satır sırası bozuyordu: ilan sayısı çift olduğu için ortadaki iki ilan medyana aynı uzaklıkta; satır sırası 118i Standart'ı seçiyordu (yüzde hatası %12,66, 87. yüzdelik), öteki aday bir A6'ydı (%2,89; `backlog/ideas.md`, 2026-11-23). Yeni kural defterde yazıyor: \|artığın\| alt medyanı; aynı değeri taşıyan ikinci bir ilan olursa `shap_summary.median_listing` durur. Seçilen ilanın \|artığı\| medyanın kendisi, ₺ hatası ilanların ortasında. |
| Toplanabilirlik doğru modelden (1.2, 5.1) | Eski rapor kat dışı SHAP için son tahmin modelinin toplanabilirlik hatasını yazıyordu. Defter kat dışı hatayı `oof_shap`'tan, son tahmin modellerininkini ayrı ayrı yazıyor; hata eşiği aşarsa lib durur. |
| `km_flat` | Adı tersti (True "düz değil" demekti). Bayrak yok; adımlar yazdırılıyor, biçimini veri testi sınıyor. |
| Yaş ve km'nin ayrı "bedeli" (3.2, 4.2, 5.4) | Eski rapor km'nin "100 bin km başına bedelini" ve "yaşlı araçta km daha az düşürür" cümlesini veriden okunur gibi yazıyordu (`backlog/ideas.md`, 2026-11-23). Defter yaş + km toplamını veriyor, ayrı sayıların bu tahmin modelinin bölüşümü olduğunu söylüyor ve 5.4'te bunu üç tahmin modeliyle gösteriyor. |
| Kendi metin işleyişli CatBoost | Etiket sorunu bu defterin yazımında bulundu; bu tahmin modelinin kategorik ve metin katkıları kullanılmıyor (yukarıda). |
| Kapılar | Eski "₺1 / 0,01 MAPE" kapısı yerine bit bit eşitlik: `shap_tools.oof_shap` farkta durur. Eski yön kapısı (işaret dönerse rapor üretilmez) veri testine ve başlık sayılarına geçti. Eski `assert`'ler (katlarda kolon sırası, toplanabilirlik) lib'de `ValueError`. |
| Grafikler ve iki grup | shap kütüphanesinin grafikleri yerine Türkçe etiketli kendi arı kovanı ve şelale grafiği (`shap_summary`). shap'in `cohorts`'u yerine aynı algoritma doğrudan scikit-learn'le (tek bölmeli karar ağacı, tohum 42, yalnız sayısal girdiler); bölme ve iki grubun değerleri eski kayıtla aynı. |
| Çıkarılanlar | Üye toplamıyla (Σ ortalama \|katkı\|) payların tamamı (sahibin kararı: yalnız parça sayısının etkisini gösteren 3.3 ve 5.5 tabloları duruyor); son tahmin modellerinde motor ve hasar için üye toplamı; kendi metin işleyişli CatBoost'un sayısal olmayan bütün sayıları ve payları; sitenin `domain.shap` dosyası ve PNG'leri (dışa aktarım, 6. aşama); figür listeleri; eski örnek ilanın etiketleri. Karşılaştırmadaki 149 "hesaplanmıyor" bunlar. |

## `clean-notebooks` dalı: hata düzeltmeleri ve sadeleştirme (2026-11-29)

Beş defterdeki yöntem pürüzleri düzeltildi ve gereksiz tekrarlar çıkarıldı:

- **2. defter (5.3) — `C(model)` kat dışı tahmin hatası ve R² çift sayımı:** `hedonic.oof_predictions` artık opsiyonel `group` argümanı alıyor; eğitimde hiç görülmemiş araç modelleri alfabetik ilk modelin (`1.4 TFSI Ambition`) yerine grup olmadan kurulan regresyona (yalnız araç modelinde genel eğitim ortalamasına) düşüyor (`r2_oof_identity_model`: 0,8220 → 0,8329, `r2_oof_model_control`: 0,9610 → 0,9612). R² ayrıştırmasında `condition_only` artık tam kimlik (`identity_full = ENGINE + CONTROLS` + araç modeli) çıkarılarak hesaplanıyor, böylece motor ve kontroller iki kez sayılmıyor.
- **4. defter (6.1) — `PRICE_CAP` tutarlılığı:** İleri testte `forward_ape` ve `oof_ape` de diğer bölümler gibi `errors.PRICE_CAP` ile kırpılmış tahminlerden hesaplanıyor; 3.4'teki grup etiketleri okunur hâle getirildi; 3.6 (araç türü tablosu) ve 3.8 (erken durdurma tekrarı) çıkarıldı; 5. bölümde eğitim (4/5 kat) ile servis (5/5 kat) emsal ölçeği farkı not edildi.
- **5. defter (5) — Bozuk `catboost_native` SHAP çıkarıldı:** CatBoost 1.2.10'un kategorik/metin katkılarındaki karıştırma ve deterministik olmama hatası nedeniyle `final_catboost_native_shap` (`lib/shap_tools.py`) ve `own_share` (`lib/shap_summary.py`) kaldırıldı; 5. bölüm LightGBM ve aynı matrisli CatBoost karşılaştırmasına odaklandı. Tek bölmeli karar ağacı (eski 4.3) ve yinelenen 5.5 çıkarıldı.
- **1. ve 3. defter sadeleştirmesi:** 1. defterde motor kuralı 2 alt başlığa indirildi, belirtilmemiş paneller doğrudan DB bayraklarından sayıldı (raw JSONL paritesi `tests/lib/test_real_data.py` tarafından korunmaya devam ediyor), `missing_list` yuvarlama-önce-ortalama hatası ve kasa tipi açıklaması düzeltildi. 2. defterde KMeans/Silhouette (4.4) ve tekrarlı sağlamlık hücreleri sadeleştirildi. 3. defterde parametre sözlük tabloları ile erken durdurma/ekleme sınaması kat tabloları kısaltıldı (41 başlık sayısı korundu).
