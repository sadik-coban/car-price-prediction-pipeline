# İkinci el araç fiyat analizi: veriden rapora

> English: [README.en.md](README.en.md)

Bu depo, ikinci el BMW ve Audi ilan verisinden çift dilli teknik ve karar raporlarına kadar uzanan analiz, modelleme ve doğrulama zincirini taşır.

**Altın kural:** Hiçbir veri sayısı elle yazılmaz. Defterlerdeki başlık sayıları [`tests/baselines/`](tests/baselines/) altında doğrulanır; raporlardaki her sayı ise doğrudan `notebooks/lib/*` modüllerinden türetilen [`reports/site_data.json`](reports/site_data.json) dosyasından okunur. Tek istisna, veriden dinamik karşılaştırma alan örnek notlarıdır ([docs/decisions.md](docs/decisions.md)).

---

## Öne çıkan sonuçlar

- **Doğruluk vs taban (`29.988` tekil BMW/Audi ilanı, 5-fold OOF):** LightGBM **`₺109.776` MAE / `%6,49` MAPE / `0,9745` R²** verir; aynı model ve model yılına bakan klasik emsal medyanı ise **`₺191.224` MAE / `%11,20` MAPE** düzeyinde kalır (`%43` daha düşük hata, araç başına `~₺81K` fark).
- **Uyarlanabilir `%90` aralık ve güven puanı:** Ölçek modeli dönem içi 5-fold OOF'ta genel **`%90,09`** kapsama tutturur (`Q1` ucuz çeyrekte `%89,9`, emsalsizde `%90,3`); ilanların **`%62,4`** kesiminde sabit marjdan daha dar bant verir ve kalibreli `±%10` isabet olasılığı (`10'da N`, Brier `0,1493`) üretir. İleri testte (`8.889` yeni ilan) MAPE `%6,78`, ölçek kapsaması `%86,8` ölçülür.
- **Raporlar ve sözlük:** [Karar notu (TR)](reports/business.tr.md) · [Teknik rapor (TR)](reports/technical.tr.md) · [Decision note (EN)](reports/business.en.md) · [Technical report (EN)](reports/technical.en.md) · [Teknik sözlük](docs/glossary.md)

![Emsal medyanı ve LightGBM MAE karşılaştırması](reports/figures/tr-01-base-vs-model.png)

---

## Zincir

```text
scraper/ -> data/raw/{audi,bmw}/<tarih>/details.jsonl
  |- db/build_duckdb.py (<- db/dblib/process_for_db.py) -> data/cars.duckdb (yarı ham)
  |    |- notebooks/1..5.py (<- notebooks/lib/*)
  |    |    |- tools/build_notebooks.py -> notebooks/1..5.ipynb (tests/baselines/*.json ile kapılı)
  |    |    |- tools/build_site_data.py -> reports/site_data.json + reports/figures/{tr,en}-01..19-*.png
  |    |    `- tools/build_reports.py (<- reports/templates/{business,technical}.yaml)
  |    |         -> reports/business.{tr,en}.md · reports/technical.{tr,en}.md
  |    `- db/build_gold_db.py (<- db/gold_rules.json) -> data/cars_gold.duckdb (API sözleşmesi)
  |         `- db/publish_data_to_s3.py -> S3 "data/cars.duckdb"
```

---

## Nasıl koşulur

```powershell
# 0) ortam (repo kökünde)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-pipeline.txt
pip install -r requirements-dev.txt

# 1) veritabanı kurulumu ve S3 yayını (opsiyonel, yeni ham veri varsa)
python db/build_duckdb.py
python db/build_gold_db.py
python db/publish_data_to_s3.py --dry-run

# 2) beş Jupytext defterini taze kernel'de baştan sona koşma / denetleme
python tools/build_notebooks.py
python tools/build_notebooks.py 1_data_and_cleaning
python tools/build_notebooks.py --check
python tools/build_notebooks.py --accept "<gerekçe>"

# 3) site verisi, 38 figür (19 TR + 19 EN) ve çift dilli raporları üretme
python tools/build_site_data.py
python tools/build_site_data.py --skip-figures
python tools/build_reports.py

# 4) doğrulama kapısı (0 ile çıkmalı)
python tools/verify.py              # hızlı kapı (~30 sn; db/, lib/, defter güncelliği, rapor tazeliği)
python tools/verify.py --data       # gerçek veri (data/) ve nitel cümle testleri dahil
```

> **Windows notu:** Araçlar ve defterler Türkçe karakter basar. Çıktı dosyaya yönlendirilirse `PYTHONIOENCODING=utf-8 PYTHONUTF8=1` ayarlayın; aksi halde cp1252 `UnicodeEncodeError` verebilir.

---

## Defterler

Defterlerin kaynağı `notebooks/<ad>.py` (Jupytext `percent` biçimi), okunan ve çıktıları saklanan hali `notebooks/<ad>.ipynb` dosyalarıdır. Düzenlemeler `.py` kaynağında yapılır; `tools/build_notebooks.py` temiz kernel ile çalıştırıp `.ipynb` çıktısını üretir.

| # | defter | konu |
|---|---|---|
| 1 | [notebooks/1_data_and_cleaning.ipynb](notebooks/1_data_and_cleaning.ipynb) | Veri yükleme, tekilleştirme, plaka kapsamı, toplama filtreleri, motor aralığı kuralı, belirtilmemiş paneller ve eksiklik sınıfları |
| 2 | [notebooks/2_what_drives_price.ipynb](notebooks/2_what_drives_price.ipynb) | Değişken bağımlılıkları, segment türetimi, log fiyat hedefi, piyasa dağılımları ve hedonik regresyon |
| 3 | [notebooks/3_price_model.ipynb](notebooks/3_price_model.ipynb) | Model karşılaştırması, taban kurallar, marka ablasyonu, LOFO öznitelik katkısı ve son LightGBM modeli |
| 4 | [notebooks/4_errors_and_interval.ipynb](notebooks/4_errors_and_interval.ipynb) | Artıklar, büyük hatalar, araç bazlı ölçekli %90 tahmin aralığı, isabet olasılığı, servis edilen aralık ve ileri test |
| 5 | [notebooks/5_shap.ipynb](notebooks/5_shap.ipynb) | Kat dışı SHAP değerleri, örnek ilan şelalesi, öznitelik payları, bağımlılık eğrileri ve LightGBM / CatBoost kıyası |

---

## Doğrulama kapısı

[`tools/verify.py`](tools/verify.py) bir değişikliğin tamamlanıp tamamlanmadığına karar veren tek komuttur (`0` çıkış kodu gerekir):

- **Hızlı katman (`python tools/verify.py`):** `tests/db/`, `tests/scraper/`, `tests/lib/`, `tests/notebooks/` (defter kaynak özetlerinin `.ipynb` içine gömülü SHA-256 özetleriyle eşleşmesi ve değer sabitlerinin [`db/observed_values.json`](db/observed_values.json) ile uyumu) ve `tests/reports/` (`reports/site_data.json`, YAML şablonlar ve üretilmiş markdown raporların bayt/yapı/gizlilik eşliği).
- **Veri katmanı (`python tools/verify.py --data`):** Gerçek `data/raw` ve `data/cars.duckdb` üzerinde `data` işaretli testleri ve 5 defterdeki nitel cümle testlerini (`tests/lib/test_real_data_*.py`) de koşturur.

Başlık sayıları bilerek değişirse `python tools/build_notebooks.py --accept "<gerekçe>"` ile onaylandıktan sonra [`tools/build_site_data.py`](tools/build_site_data.py) ve [`tools/build_reports.py`](tools/build_reports.py) yeniden çalıştırılır.

---

## Belgeler

- Raporlar: [Karar notu (TR)](reports/business.tr.md) · [Teknik rapor (TR)](reports/technical.tr.md) · [Decision note (EN)](reports/business.en.md) · [Technical report (EN)](reports/technical.en.md)
- [Veritabanı notları](docs/database.md) ([English](docs/database.en.md)): yarı ham `cars.duckdb`, gözlenen değerler kaydı ve API için `cars_gold.duckdb` sözleşmesi
- [Kararlar ve sınırlar](docs/decisions.md) ([English](docs/decisions.en.md)): yöntem seçimleri, gizlilik sınırları ve tarihsel kayıtlar
- [Defter zayıflıkları ve açık noktalar](docs/notebook-weaknesses.md): bilinen sınırlamalar, otomatik test kapsamı ve kapatılan maddeler
- [Teknik sözlük](docs/glossary.md) ([English](docs/glossary.en.md)): raporlarda geçen 27 temel istatistik, modelleme, kalibrasyon ve SHAP teriminin kısa açıklamaları
- [Açık fikirler](backlog/ideas.md): mevcut kapsam dışında bırakılan sonraki iyileştirme fikirleri

---

## İçerik

| yol | açıklama |
|---|---|
| `scraper/` | Yerel veri toplamada kullanılan `collection_config.json` ve `collection.py` ayar/yardımcı dosyaları (kazıma betiklerinin kendisi depoda yer almaz) |
| `db/` | `build_duckdb.py` (ham JSONL -> yarı ham `data/cars.duckdb`), `build_gold_db.py` (`gold_rules.json` ile API sözleşmesine uygun `data/cars_gold.duckdb`), `publish_data_to_s3.py`, `observed_values.json` ve `db/dblib/` yardımcı modülleri |
| `notebooks/` | 5 Jupytext Python kaynağı (`1..5.py`), çıktılı defterler (`1..5.ipynb`) ve paylaşılan hesaplama kütüphanesi (`notebooks/lib/`) |
| `tools/` | `build_notebooks.py`, `build_site_data.py`, `build_reports.py`, `verify.py` ve `observed_values.py` |
| `reports/` | YAML şablonları (`reports/templates/`), üretilmiş `site_data.json`, 38 figür (`reports/figures/{tr,en}-01..19-*.png`) ve `business.{tr,en}.md` / `technical.{tr,en}.md` |
| `tests/` | `db/`, `scraper/`, `lib/`, `notebooks/`, `reports/` test paketleri ve `baselines/*.json` referans başlık sayıları |
| `docs/` · `backlog/` | Veritabanı ve karar belgeleri, defter zayıflıkları kaydı ve açık fikirler listesi |

### Depo dışında bırakılanlar (`.gitignore`)

- `data/`: Ham tarama dosyaları, `cars.duckdb`, `cars_gold.duckdb`, model/OOF önbellekleri ve büyük artefaktlar (kök-çapalı `/data/` kuralıyla dışarıda tutulur).
- `archive/`: Eski zincirden kalan yedekler, deneyler, dondurulmuş eski çıktılar, tamamlanmış planlar (`plans-completed/`) ve geri çekilen planlar (`plans-withdrawn/`). Dizin: `archive/README.md`.
- `.claude/`, `.env`, `.venv/`, `.venv-tool/`: Yerel ortam, gizli anahtarlar ve ajan yapılandırmaları.
