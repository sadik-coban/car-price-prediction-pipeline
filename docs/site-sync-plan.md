# Faz 2 Yol Haritası — `sadik-portfolio` Güncelleme ve Senkronizasyon Planı

Bu belge, `cardatasys` (`site-reports` dalı) üzerinde üretilen temiz v2 `reports/site_data.json`, iki dilli raporlar (`reports/business.{tr,en}.md`, `reports/technical.{tr,en}.md`) ve görseller (`reports/figures/{tr,en}-*.png`) hazır olduktan sonra `sadik-portfolio` deposunda uygulanacak değişikliklerin kaydıdır.

## 1. Sekme Sadeleştirmesi (`7 → 5 sekme`)

`app/_site/FinalShell.tsx` yan menüsü **5 net sekmeye** indirilir:
- **Genel Bakış** (`/projects/car-price`) — `FinalOverview.tsx`
- **Pano** (`/projects/car-price/dashboard`) — `FinalBiDashboard.tsx`
- **Fiyat Tahmini** (`/projects/car-price/predict`) — `FinalPredict.tsx`
- **Karar Notu** (`/projects/car-price/report`) — `business.{tr,en}.md`
- **Teknik Rapor** (`/projects/car-price/report/technical`) — `technical.{tr,en}.md` (SHAP bölümü dâhil)

Kaldırılan / birleştirilen sekmeler ve ilgili temizlikler:
- **`drift` sekmesini kaldır:** `app/_site/drift/`, `app/[lang]/projects/car-price/drift/page.tsx` rota/menü kaydı, `FinalOverview.tsx` içindeki `"drift KS · PSI · EMD"` ve `/api/data-drift` vurguları, `site-config.ts` ve `app/_site/home/content.ts` açıklamalarındaki `"drift monitoring"` ifadeleri temizlenir.
- **Ayrı `shap` sekmesini kaldır + yönlendir:** Yan menüden çıkarılır; eski bağlantıların kırılmaması için `/projects/car-price/shap` adresi `/projects/car-price/report/technical#s-5` (SHAP bölümü) hedefine kalıcı yönlendirme (`redirect`) verir.
- **`NotebookShell.tsx` kardeş rapor bağlantıları:** 3'ten 2'ye (`Karar notu ↔ Teknik rapor`) düşürülür.

## 2. Tek Veri Dosyası ve Varlık Temizliği

- **Tek `public/site_data.json`:** Şu anki `public/site_data.json` (ana sayfa kartı), `public/report-data.json` (genel bakış + Plotly figürleri) ve eski `public/text_data.json` ayrımı kaldırılır. Tüm site `cardatasys/reports/site_data.json` dosyasının birebir kopyası olan tek `public/site_data.json` (v2 şeması) üzerinden beslenir.
- **Bileşen güncellemeleri:** `FinalOverview.tsx`, `app/_site/home/content.ts`, `lib/data.ts` ve `app/_site/reports/figures.tsx` yeni temiz v2 şemaya bağlanır.
- **Ölü dosya temizliği:**
  - `public/report-data.json`, `public/text_data.json`
  - Eski `public/figures/*` ve `public/shap/*`
  - Kaldırılan `public/report-figures/car-price/*-13-drift*`, `*-14-drift*`, `*-15-backtest*`
  - `content/reports/car-price/shap.{tr,en}.md`
  - Kullanılmayan `app/_site/report-v1/` ve `app/_site/report/` kalıntıları
- **Rapor senkronizasyonu:** `content/reports/car-price/{business,technical}.{tr,en}.md` ve `public/report-figures/car-price/{tr,en}-*.png` dosyaları `cardatasys/reports/` çıktılarından birebir kopyalanır.

## 3. Servis ve Tahmin Sayfası Senkronizasyonu (`/api/predict` + `FinalPredict.tsx`)

- **Mevcut uyumsuzluk:** `sadik-portfolio/api/app/services/lgb_service.py` ve `FinalPredict.tsx` şu an eski tek `CONFORMAL_Q` (`−%13,2 / +%15,2`) kuralını kullanıyor ve `FinalOverview.tsx` da bu eski aralığı yazıyor.
- **Hedef durum:**
  1. Model paketi ve `lgb_service.py` güncel `encoders` / ölçek modeli (`s`) + emsal tablosu + `k` ile uyumlu aralık ve `"10'da N"` isabet olasılığı döndürecek şekilde yükseltilir.
  2. `FinalPredict.tsx` ve `FinalOverview.tsx` bu güncel çıktıyı yansıtacak şekilde güncellenir (geçiş tamamlanana kadar sitede servis davranışıyla çelişen ifade bırakılmaz).

## 4. Pano (`FinalBiDashboard.tsx`) Filtreye Duyarlı İyileştirmeler

Bazı filtre kombinasyonlarında tek sütuna/dilime düşen veya gürültü üreten grafikleri temizlemek için 3 kural uygulanır:

1. **Kilitli eksen kartlarını otomatik gizle:**
   - Seçili `yakıt` filtresi varsa → *Yakıt Dağılımı* ve *Yakıt × Yıl* gizlenir.
   - Seçili `segment` veya tek segmentli `seri` varsa → *Segmente Göre Ortalama Fiyat* ve *Segmente Göre Ağır Hasar Oranı* gizlenir.
   - Seçili `marka` varsa → *Markaya Göre Fiyat Aralığı* gizlenir ve *KM vs Fiyat* marka ayrımı uyarlanır.
   - Seçili `hasar` (`Temiz` / `Ağır hasarlı`) varsa → *Ağır Hasarın Fiyat Etkisi* ve *Segmente Göre Ağır Hasar Oranı* gizlenir.
   - Seçili `seri` varsa → *Seri × Model Yılı* matrisi veya tek yıla inen *Yıla Göre Ortalama Fiyat* gizlenir.
   - Sekme çubuğunun sağında gizlenen kart sayısını gösteren küçük bir bilgi rozeti gösterilir.
2. **Düşük örneklem (`n`) korumaları ve adaptif yoğunluk/saçılım:**
   - Kutu grafiğinde (Kasa Tipine Göre Fiyat) ve Türkiye Haritası medyan görünümünde grup/il başına en az `n >= 5` eşiği uygulanır (`n < 5` gruplar gri/hariç tutulur).
   - *KM × Fiyat Yoğunluğu* ısı haritası için toplam `n >= 30` eşiği uygulanır.
   - Tekrarı azaltmak için `n >= 500` iken **KM × Fiyat Yoğunluğu (heatmap)**, daraltılmış filtrelerde (`n < 500`) ise **KM vs Fiyat (scatter)** gösterilir.
3. **Filtreden bağımsız metrikleri ayır:**
   - *Çekim başına ilan sayısı* ve *ort. tramer (genel)* gibi yalnızca tüm veri kümesine ait sabit kartlar yalnızca filtre uygulanmadığında gösterilir ya da üstteki kapsam bandına taşınır.
