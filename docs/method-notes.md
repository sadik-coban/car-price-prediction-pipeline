# Yöntem ve Algoritma Notları

> ← [README](../README.md)

`cardatasys` analiz ve modelleme zincirindeki temel yöntemlerin kısa algoritma özetleri ve birebir kod karşılıkları.

---

## 1. Hedonik Modelde Araç Modeli Kontrollü Etki (Fixed Effects / Grup İçi Dönüşüm)

Model kontrollü hedonik regresyon, yüzlerce `C(model)` kuklası (dummy) eklemek yerine **sabit etkili grup içi dönüşüm (within-transformation / Frisch-Waugh)** ile kurulur. Matematiksel olarak her araç modeline ayrı sabit terim vermekle birebir aynı katsayıları üretir; ancak tasarım matrisini büyütmez ve tam rankı korur.

### Algoritma (adım adım)

1. **Tasarım matrisini kur:** `y = log_price` ve `X` (yaş, km, ağır hasar, boyalı/değişen parça, motor, kontroller) `patsy.dmatrices` ile oluşturulur.
2. **Araç modeli ortalamasını çıkar (demeaning):** Her satır için hem `y` hem `X`'teki her sütundan kendi araç modelinin (`g = model`) ortalaması çıkarılır:
   - `y_tilde[i,g] = y[i,g] - mean_g(y)`
   - `X_tilde[i,g] = X[i,g] - mean_g(X)`
   Böylece her modelin kendi taban fiyat seviyesi silinir; regresyon yalnızca **aynı araç modelinin kendi içindeki** fiyat farklarını görür.
3. **Sabit ve doğrusal bağımlı sütunları ele:** Model içinde değişmediği için sıfırlanan (sabit terim, marka vb.) veya rank artırmayan sütunlar atılır; tasarımın tam ranklı olduğu doğrulanır.
4. **Kümeli OLS kur:** `y_tilde` üzerine `X_tilde` ile OLS kurulur; standart hatalar **araç modeline göre kümelenir** (`cluster="model"`) ve `G - 1` serbestlik dereceli `t` dağılımı ile %95 güven aralığı hesaplanır.
5. **Log katsayıyı yüzdeye çevir:** `% etki = 100 * (exp(beta) - 1)`.

### Kod ([`notebooks/lib/hedonic.py`](../notebooks/lib/hedonic.py))

```python
def fit_clustered(table, formula, cluster, absorb=None, tracked=()):
    # 1) Tasarım matrisi (y = log_price, X = özellikler)
    y, X = patsy.dmatrices(formula, table, return_type="dataframe", NA_action="raise")
    y = y.iloc[:, 0]
    y_fit = y

    # 2) Model kontrolü: her araç modelinin kendi ortalamasını çıkar (Fixed Effects)
    if absorb:
        groups = pd.factorize(table[absorb])[0]
        X = X - X.groupby(groups).transform("mean")
        y_fit = y - y.groupby(groups).transform("mean")

        # 3) Sıfırlanan veya rank artırmayan sütunları at (tam rank garantisi)
        keep = []
        for column in X.columns:
            if np.abs(X[column]).max() > 1e-9 and np.linalg.matrix_rank(X[keep + [column]].values) == len(keep) + 1:
                keep.append(column)
        X = X[keep]

    # 4) Araç modeline göre kümeli standart hatalı OLS
    clusters = pd.factorize(table[cluster])[0]
    fit = sm.OLS(y_fit, X).fit(cov_type="cluster", cov_kwds={"groups": clusters}, use_t=True)
    return fit, float(1 - (fit.resid ** 2).sum() / ((y - y.mean()) ** 2).sum())
```

**Çağrılışı** ([`notebooks/2_what_drives_price.py`](../notebooks/2_what_drives_price.py)):

```python
fit, r2 = hedonic.fit_clustered(reg_table, formula, cluster="model", absorb="model", tracked=TERM_NAMES)
coefs = hedonic.coefficient_table(fit, TERM_NAMES)  # 100 * (exp(coef) - 1) + %95 GA
```

**Kat dışı sabit etki notu (`oof_predictions`):** Kat dışı `R²` hesabında aynı grup içi dönüşüm yalnızca eğitim katlarında kurulur; doğrulama katında eğitimde görülen araç modellerine `mean(y_train - X_train @ beta_w)` sabit etkisi eklenir, eğitimde hiç görülmemiş bir model gelirse temel `X @ beta_base` tahminine düşülür.

---

## 2. %90 Tahmin Aralığı Kalibrasyonu: Tek Pay vs Ölçek Modeli ve İsabet Olasılığı

Her iki kalibrasyon yöntemi de log fiyat ölçeğinde simetrik yarı genişlik `r` ile `[expm1(log_pred - r), expm1(log_pred + r)]` aralığını kurar ([`notebooks/lib/interval.py`](../notebooks/lib/interval.py)). Log ölçekte `r`, sonlu örneklem conformal yüzdeliği `ceil((n + 1) * 0.90)` ile seçilir:

```python
def conformal_quantile(values, level=0.90):
    ordered = np.sort(np.asarray(values, dtype=float))
    rank = int(np.ceil((len(ordered) + 1) * level))
    return float(ordered[rank - 1])
```

### A) Eski Yöntem: Tek Pay Çapraz Kalibrasyonu (`cross_single_q`)

1. **Hata dizisini kur:** `abs_err = |log1p(price) - log1p(pred_price)|` kat dışı mutlak log hatalarıdır.
2. **Kat dışı tek pay:** Her `k` katı için kalan 4 katın `abs_err` değerlerinin `%90` sonlu örneklem yüzdeliği `q` seçilir (`r[fold == k] = q`).
3. **Sınırı:** Heteroskedastik yapıyı görmez. Herkese aynı sabit bandı (`-%13,2 / +%15,2`) verdiği için ucuz (`Q1`) ve emsalsiz araçlarda kapsaması düşer, pahalı araçlarda gereksiz genişler.

```python
def cross_single_q(abs_err, fold, level=0.90):
    q = np.empty(len(abs_err))
    for k in np.unique(fold):
        q[fold == k] = conformal_quantile(abs_err[fold != k], level)
    return q
```

### B) Yeni Yöntem: Ölçek Modeli Çapraz Kalibrasyonu (`cross_scale`)

Tek payın yerine araç özelliklerine göre beklenen belirsizliği tahmin eden bir **ölçek modeli `s(x)`** konur; yarı genişlik `r = k * s(x)` olur.

1. **Emsal sayısı (`other_fold_counts`):** Her ilanın `(model, gb_year)` hücresindeki diğer katlarda yer alan emsal sayısı hesaplanır (kendi katı sayılmaz).
2. **Ölçek matrisi (`scale_matrices`):** Tahmin modelinin metin dışı öznitelikleri + `log_pred` + `comparables` sütunu alınır.
3. **Ölçek modeli (`fit_scale`):** `abs_err` hedefi üzerine küçük bir `LGBMRegressor` eğitilir; yalnızca `comparables` sütununda `monotone_constraints = -1` (emsal arttıkça belirsizlik artamaz) uygulanır. Tahmin alttan `S_FLOOR = 0.02` ile kırpılır.
4. **Çifte (iç içe) sızıntısız kalibrasyon (`cross_scale`):**
   - Dış kat (`k`): `s[fold == k]`, kalan 4 katla eğitilmiş ölçek modelinden (`nested_scale`) alınır.
   - İç kalibrasyon (`j != k`): Kalan 4 katın her `j` parçası, diğer 3 katla eğitilmiş bir `s_inner` modeliyle puanlanır (`20` küçük model). Böylece normalize skorlar `score = abs_err / s_inner` ne `s` ne `k` tarafında puanlanan katı görmez.
   - `k_fold = conformal_quantile(inner_scores, 0.90)` seçilir ve dış kat aralığı `r = k_fold * s[fold == k]` olarak kurulur.

```python
def cross_scale(table, abs_err, log_pred, comparables, fold, level=0.90):
    s = nested_scale(table, abs_err, log_pred, comparables, fold)
    rows, r, p, k_by_fold = np.arange(len(abs_err)), np.empty(len(abs_err)), np.empty(len(abs_err)), []
    for k in np.unique(fold):
        calibration, scored = fold != k, fold == k
        inner = []
        for j in np.unique(fold[calibration]):
            train = calibration & (fold != j)
            X_tr, X_va, cat = scale_matrices(table, rows[train], rows[fold == j], log_pred, comparables)
            inner.append(abs_err[fold == j] / predict_scale(fit_scale(X_tr, abs_err[train], cat), X_va))
        inner = np.sort(np.concatenate(inner))
        k_by_fold.append(conformal_quantile(inner, level))
        r[scored] = k_by_fold[-1] * s[scored]
        p[scored] = p_within(inner, s[scored])
    return {"s": s, "scores": abs_err / s, "r": r, "p": p, "k_by_fold": k_by_fold}
```

### C) Ek Çıktı: ±%10 İsabet Olasılığı (`p_within` ve `shown`)

Aynı iç içe normalize skorlar (`inner = abs_err / s`) ek bir model eğitmeden log-simetrik `±%10` bandı (`|log1p(price) - log1p(pred)| <= log1p(0.10)`) içinde kalma olasılığını da verir:

1. Hata sınırını ölçeğe böl: `cut = log1p(0.10) / s(x)`.
2. Sıralı `inner` skorlarının `cut` altındaki payını bul: `p = searchsorted(sorted_scores, cut) / len(sorted_scores)`.
3. Kullanıcı gösterimi (`shown`): `min(floor(10 * p), 9)` ile **"10'da N"** güven puanı üretilir (`10'da 1` ile `10'da 9` arası).

**Canlı serviste kullanım:** Tüm veriyle eğitilen tek `fit_scale_all` modeli, OOF skorlarından çıkan tek çarpan (`k = 2.0874`) ve sıralı skor dizisi `encoders.pkl` içine konur; her istekte `s = predict_scale(...)`, `r = k * s` ve `p = p_within(sorted_scores, s)` hesaplanır.

---

## 3. İki Model Mimarisi: Ana Fiyat Modeli ve Yan Ölçek Modeli (Eğitim Kodu)

Evet, sistemde **iki ayrı `LGBMRegressor` modeli** kurulur: biri fiyatı tahmin eder ([`notebooks/lib/model.py`](../notebooks/lib/model.py)), diğeri ana modelin ne kadar yanılacağını tahmin ederek aralığı ayarlar ([`notebooks/lib/interval.py`](../notebooks/lib/interval.py)).

| Özellik | 1. Ana Fiyat Modeli (`final`) | 2. Yan Ölçek Modeli (`scale`) |
|---|---|---|
| **Görevi** | İlanın fiyatını tahmin etmek | Ana modelin beklenen mutlak hatasını (`s`) tahmin etmek |
| **Hedef (`y`)** | `log1p(price)` | OOF mutlak log hata: `abs_err = |log1p(price) - oof_log_pred|` |
| **Girdi öznitelikleri** | Kategorikler + sayısallar + `model` (150) ve `series` (20) TF-IDF+SVD | Kategorikler + sayısallar (TF-IDF+SVD yok) + `oof_log_pred` + `comparables` (emsal sayısı) |
| **Ağaç karmaşıklığı** | Büyük/esnek: `num_leaves=128`, `min_child_samples=20`, `n_estimators=258` | Küçük/düzenlileştirilmiş: `num_leaves=15`, `min_child_samples=100`, `n_estimators=300`, `subsample=0.8`, `colsample_bytree=0.8` |
| **Ek kısıt** | Yok | `comparables` üzerinde `monotone_constraints=-1` (emsal arttıkça belirsizlik artamaz) + `s >= 0.02` (`S_FLOOR`) |

### Uçtan Uca Eğitim ve Tahmin Kodu

```python
import lightgbm as lgb
import numpy as np

# === ADIM 1: Ana model için 5 katlı CV (OOF hatalarını ve ağaç sayısını bul) ===
# Önemli: Yan model, ana modelin eğitim (in-sample) hatalarıyla değil,
# görmediği katlardaki (OOF) gerçekçi hatalarıyla eğitilir.
oof_log_pred = np.zeros(len(table))
cv_trees = []

for train, valid in cv_folds:
    X_tr, X_va, cat_cols = model.fold_matrices(table, train, valid)  # TF-IDF+SVD dahil
    m = lgb.LGBMRegressor(
        n_estimators=900, learning_rate=0.05, num_leaves=128,
        min_child_samples=20, random_state=42, deterministic=True,
    )
    m.fit(
        X_tr, np.log1p(table["price"].iloc[train]),
        categorical_feature=cat_cols,
        eval_X=(X_va,), eval_y=(np.log1p(table["price"].iloc[valid]),),
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    oof_log_pred[valid] = m.predict(X_va)
    cv_trees.append(int(m.best_iteration_))

final_trees = int(np.median(cv_trees))  # 5 katın medyanı = 258 ağaç
abs_err = np.abs(np.log1p(table["price"]) - oof_log_pred)

# === ADIM 2: Ana Fiyat Modeli (final) - tüm ilanlarla eğitim ===
X_all, _, cat_all = model.fold_matrices(table, all_rows, all_rows)
final_model = lgb.LGBMRegressor(
    n_estimators=final_trees, learning_rate=0.05, num_leaves=128,
    min_child_samples=20, random_state=42, deterministic=True,
)
final_model.fit(X_all, np.log1p(table["price"]), categorical_feature=cat_all)

# === ADIM 3: Yan Ölçek Modeli (scale) - OOF mutlak hataları üzerinde eğitim ===
# TF-IDF+SVD çıkarılır; yerine `oof_log_pred` ve kat dışı `comparables` eklenir.
X_scale, _, scale_cat = interval.scale_matrices(
    table, all_rows, all_rows, oof_log_pred, comparables_oof
)
monotone = [-1 if c == "comparables" else 0 for c in X_scale.columns]

scale_model = lgb.LGBMRegressor(
    n_estimators=300, learning_rate=0.05, num_leaves=15,
    min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    monotone_constraints=monotone, random_state=42, deterministic=True,
)
scale_model.fit(X_scale, abs_err, categorical_feature=scale_cat)

# === ADIM 4: Canlı Tahmin (iki model arka arkaya çalışır) ===
# 1) Ana model fiyatı tahmin eder
log_pred = float(np.clip(final_model.predict(X_new)[0], 0, np.log1p(15_000_000)))  # errors.PRICE_CAP = 1.5e7 (veri tavanı 6,5M, servis kırpma sınırı 15M)
pred_price = np.expm1(log_pred)

# 2) Yan model aynı araç + log_pred + emsal sayısına bakıp ölçeği tahmin eder
s = float(np.clip(scale_model.predict(X_new_scale)[0], 0.02, None))
r = k * s                                        # k = 2.0874 (%90 conformal çarpan)
low, high = np.expm1(log_pred - r), np.expm1(log_pred + r)
p_hit = interval.p_within(sorted_oof_scores, s)  # ±%10 isabet olasılığı -> "10'da N"
```

---

## 4. Ölçek Modelinde `S_FLOOR = 0.02` ve `monotone_constraints = -1` Neden ve Nasıl Çalışır?

Bu iki kural [`notebooks/lib/interval.py`](../notebooks/lib/interval.py) içinde tek seferde tanımlanmış tasarım ve güvenlik sınırlarıdır; ikisi de hiperparametre aramasıyla değil, modelin mantıksız veya sayısal olarak bozuk çıktılar üretmesini engellemek için konmuştur.

### A) Neden `S_FLOOR = 0.02` (Alt Sınır)?

1. **Bölme güvenliği (sayısal koruma):** `s(x)` iki kritik yerde **paydada** yer alır:
   - Conformal skor: `score = abs_err / s`
   - İsabet olasılığı eşiği: `cut = log1p(0.10) / s`
   Ölçek modeli düz `LGBMRegressor` olduğu için teorik hedef `abs_err >= 0` olsa da uç yapraklarda `0`, `0`'a çok yakın veya hafif negatif tahmin üretebilir. `s <= 0` bölme hatası/işaret bozulması yaratır; `0.0001` gibi aşırı küçük `s` ise `abs_err / s` skorunu patlatır ve kalibrasyon yüzdeliğini bozar.
2. **Aşırı dar (gerçekdışı) bantları önleme:** `0.02` log puan yaklaşık **%2** temel hata ölçeğine karşılık gelir. Conformal çarpan `k = 2.0874` ile çarpıldığında izin verilen en dar %90 yarı genişlik `r >= 2.0874 * 0.02 = 0.0417`, yani en dar fiyat bandı yaklaşık **`-%4,1 / +%4,3`** olur. İkinci el ilan verisinde pazarlık/donanım gürültüsü yüzünden bunun altındaki bir aralık gerçekçi değildir.

```python
def predict_scale(regressor, X):
    """s(x): ölçek modelinin tahmini, S_FLOOR (0.02) altından kırpılmış."""
    return np.clip(regressor.predict(X), S_FLOOR, None)
```

### B) `monotone_constraints` Nasıl Çalışır ve Neden `-1`?

LightGBM'de `monotone_constraints` listesi her sütun için üç değerden birini alır:
- **`0`:** Kısıt yok (ağaç serbestçe yukarı da aşağı da bölebilir).
- **`+1`:** Artan (monoton azalmayan) ilişki: özellik arttıkça tahmin düşemez.
- **`-1`:** Azalan (monoton artmayan) ilişki: özellik arttıkça tahmin **artamaz**.

**Neden `-1`?**
Burada özellik **`comparables` (emsal sayısı)**, hedef ise **belirsizlik/hata ölçeği `s`** değeridir. Aynı `(model, gb_year)` hücresinde benzer ilan sayısı arttıkça tahmin belirsizliğinin artmaması beklenir (*"daha çok emsal, aralığı hiç genişletmez"*). Öteki tüm sütunlar `0`, yalnızca `comparables` sütunu `-1` alır:

```python
monotone = [-1 if column == COMPARABLES else 0 for column in X.columns]
regressor = lgb.LGBMRegressor(**SCALE_PARAMS, monotone_constraints=monotone)
```

**Ağaç içinde mekanizma nasıl işler?**
1. LightGBM ağaç kurarken `comparables <= esik` biçiminde bir bölünme adayı denediğinde sol çocuğun (`comparables` küçük) tahmini sağ çocuğun (`comparables` büyük) tahmininden **küçükse** bu bölünmeyi yasaklar (kazancı eler): her zaman `tahmin_sol >= tahmin_sağ` şartını zorlar.
2. Ardından o iki çocuğun altındaki dallara da üst/alt yaprak sınırlarını (`[min, max]` aralığı) aşağı doğru taşır; böylece alt dallardaki diğer bölünmeler de `comparables` eksenindeki bu sıralamayı sonradan bozamaz.
3. Kısacası bir ağacın gürültülü bir yaprakta *"emsal 5'ten 20'ye çıkınca hata payı biraz büyüsün"* diye ters yönde sıçrama yapmasını yapısal olarak imkansız kılar.
4. **Not:** Bu bir tasarım kuralıdır; asıl amacı arayüzde emsal arttıkça aralığın genişlemesi gibi ters sezgili durumları engellemektir.

---

## 5. Tek Paylı (Eski) Kalibrasyonda Kaç Model Var, Nasıl Çalışır?

Tek paylı yöntemde **yalnızca 1 model** vardır: **ana fiyat tahmin modeli (`final`, `LGBMRegressor`)**. Yanında ikinci bir makine öğrenmesi modeli eğitilmez ([`notebooks/lib/model.py`](../notebooks/lib/model.py), [`notebooks/lib/interval.py`](../notebooks/lib/interval.py)).

| Özellik | Tek Paylı Yöntem (`CONFORMAL_Q`) |
|---|---|
| **Model sayısı** | **1 model** (`LGBMRegressor`, fiyat tahmini) |
| **Hedef (`y`)** | `log1p(price)` |
| **Girdi öznitelikleri** | Kategorikler + sayısallar + `model` (150) ve `series` (20) TF-IDF+SVD |
| **Aralık nasıl hesaplanır?** | Modelin OOF mutlak log hatalarının (`abs_err`) %90 conformal yüzdeliği tek bir skaler sayıdır (`q = 0.1412`) |
| **Canlıda aralık** | Her araç için sabit: `expm1(log_pred - q)` ve `expm1(log_pred + q)` (`-%13,2 / +%15,2`) |
| **Ne yapamaz?** | Belirsizliği araca göre ayıramaz (ucuz/emsalsizde düşük kapsama, pahalıda gereksiz genişlik) ve araca özel `"10'da N"` puanı üretemez |

### Eğitim ve Tahmin Kodu (Tek Model)

```python
import lightgbm as lgb
import numpy as np

# === ADIM 1: Ana model için 5 katlı CV (OOF hatalarını topla) ===
oof_log_pred = np.zeros(len(table))
cv_trees = []

for train, valid in cv_folds:
    X_tr, X_va, cat_cols = model.fold_matrices(table, train, valid)
    m = lgb.LGBMRegressor(
        n_estimators=900, learning_rate=0.05, num_leaves=128,
        min_child_samples=20, random_state=42, deterministic=True,
    )
    m.fit(
        X_tr, np.log1p(table["price"].iloc[train]),
        categorical_feature=cat_cols,
        eval_X=(X_va,), eval_y=(np.log1p(table["price"].iloc[valid]),),
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    oof_log_pred[valid] = m.predict(X_va)
    cv_trees.append(int(m.best_iteration_))

final_trees = int(np.median(cv_trees))  # 258 ağaç
abs_err = np.abs(np.log1p(table["price"]) - oof_log_pred)

# === ADIM 2: Tek Sabit Pay (q) ===
# Değerlendirmede her katın q'su kalan 4 kattan seçilir (cross_single_q).
# Servis tarafında tüm OOF hatalarının %90 conformal yüzdeliği tek sayı olarak saklanır:
q = interval.conformal_quantile(abs_err, level=0.90)  # ~ 0.1412

# === ADIM 3: Tek Model (final) - tüm ilanlarla eğitim ===
X_all, _, cat_all = model.fold_matrices(table, all_rows, all_rows)
final_model = lgb.LGBMRegressor(
    n_estimators=final_trees, learning_rate=0.05, num_leaves=128,
    min_child_samples=20, random_state=42, deterministic=True,
)
final_model.fit(X_all, np.log1p(table["price"]), categorical_feature=cat_all)

# === ADIM 4: Canlı Tahmin (ikinci model yok, doğrudan sabit ±q uygulanır) ===
log_pred = float(np.clip(final_model.predict(X_new)[0], 0, np.log1p(15_000_000)))  # errors.PRICE_CAP = 1.5e7 (veri tavanı 6,5M, servis kırpma sınırı 15M)
pred_price = np.expm1(log_pred)
low, high = np.expm1(log_pred - q), np.expm1(log_pred + q)  # her araçta -%13,2 / +%15,2
```

---

## 6. Modellerin Kayıp (Loss) Fonksiyonları

Kodda eğitilen üç modelin de hedefi ve kayıp fonksiyonu açıkça log/artık ölçeğinde **L2 (kareli hata)** ailesindendir ([`notebooks/lib/hedonic.py`](../notebooks/lib/hedonic.py), [`notebooks/lib/model.py`](../notebooks/lib/model.py), [`notebooks/lib/interval.py`](../notebooks/lib/interval.py)). Eski tek paylı kalibrasyonda ise ikinci bir ML modeli yoktur; yalnızca sıralı hata dizisinin `%90` yüzdeliği alınır.

| Model | Sınıf / Çağrı | Hedef (`y`) | Loss Fonksiyonu | Neyi tahmin eder? |
|---|---|---|---|---|
| **1. Hedonik Regresyon** | `statsmodels.api.OLS(y_fit, X)` | `log1p(price)` (model ortalamasından çıkarılmış `y_tilde`) | **OLS / L2 (SSE)**: `sum((y_tilde - X_tilde @ beta)^2)` | Araç kimliği sabitken her özniteliğin ortalama log-fiyat etkisini |
| **2. Ana Fiyat Modeli** | `lgb.LGBMRegressor(**LGB_PARAMS)` (`objective` varsayılan) | `log1p(price)` | **LightGBM `regression` / L2 (MSE)** *(erken durdurma metriği: `rmse`)* | Log fiyatta koşullu ortalamayı `E[log(1+price) | x]` |
| *(Karşılaştırma: CatBoost)* | `CatBoostRegressor(**CB_PARAMS)` | `log1p(price)` | **`loss_function="RMSE"`** (log ölçekte L2) | Aynı log-fiyat hedefinde koşullu ortalamayı |
| **3. Yan Ölçek Modeli** | `lgb.LGBMRegressor(**SCALE_PARAMS)` (`objective` varsayılan) | `e = |log1p(price) - oof_log_pred|` | **LightGBM `regression` / L2 (MSE)** (`monotone_constraints` ile) | Ana modelin beklenen mutlak log hatasını `E[|e| | x]` |

### Neden Bu Kayıplar Seçildi?

1. **Log fiyat üzerinde L2 (~oransal / RMSLE kaybı):** `log1p(price)` üzerinde MSE küçültmek, TL cinsinden sabit tutarı değil **yüzdesel sapmayı** cezalandırır. Örneğin `₺500K` bir araçta `₺50K` hata (`~%10`), `₺5M` bir araçta `₺50K` hatadan (`~%1`) çok daha yüksek kayıp yazar; böylece lüks araçlar tüm kaybı tek başına domine etmez.
2. **Ölçek modelinde `abs_err` üzerinde L2:** Amaç quantile regresyonla doğrudan uç tahmin etmek değil, ana modelin beklenen hata büyüklüğünü `s(x)` kestirmektir. Bu model kareli kayıpla `0` veya hafif negatif uç değerler üretebildiği için çıktısı alttan `S_FLOOR = 0.02` ile kırpılır; gerçek `%90` kapsama garantisini ise `s(x)` değil, devamındaki **conformal çarpan `k = 2.0874`** verir.

---

## 7. Çeyrek (Q1-Q4) Başına %90 Kapsama Nasıl Ölçülüyor?

4.2'deki Q1-Q4 kapsama oranları, 29.988 ilanın kat dışı tahminleri üzerinden dört adımda hesaplanır ([`notebooks/4_errors_and_interval.py`](../notebooks/4_errors_and_interval.py), [`notebooks/lib/interval.py`](../notebooks/lib/interval.py)):

1. **Çeyrekleri kur (`pd.qcut(pred, 4)`):** İlanlar gerçek fiyata göre değil **tahmin edilen fiyata (`pred`)** göre 4 eşit gruba (`n = 7.497` ilan / çeyrek; sınırlar yaklaşık `₺1,15M`, `₺1,53M`, `₺2,26M`) bölünür.
   - *Neden `pred`?* Gerçek fiyata (`price`) göre bölmek ortalamaya dönüş (regression-to-the-mean) yanlılığı üretir (pahalı araçlar eksik tahmin edilmiş, ucuzlar fazla tahmin edilmiş görünür) ve canlıda gerçek fiyat zaten bilinmez.
2. **Sızıntısız aralık kur (`interval.interval`):** Her ilanın `pred` değeri etrafında hem `q_single` (kalan 4 kattan tek pay) hem `r_scale` (iç içe çapraz kalibreli `k_fold * s`) için `[low, high] = expm1(log1p(pred) ± r)` bandı hesaplanır (`[0, PRICE_CAP]` aralığına kırpılır).
3. **İçinde mi? (`interval.inside`):** Her ilan için `covered_i = (price_i >= low_i) & (price_i <= high_i)` ikili göstergesi üretilir (`True` = 1, `False` = 0).
4. **Çeyrek ortalaması:** Her çeyrekte `100 * mean(covered)` alınır; bu da o fiyat bandındaki ilanların yüzde kaçında gerçek fiyatın aralığın içine düştüğünü verir.

```python
# 1) İlanları tahmin edilen fiyata (pred) göre 4 eşit çeyreğe böl
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]
quarter = pd.qcut(pred, 4, labels=QUARTERS).astype(str)

# 2-3) Her ilan için gerçek fiyat [low, high] aralığının içinde mi? (True/False)
covered = {
    "single": interval.inside(price, pred, q_single),  # (price >= low) & (price <= high)
    "scale":  interval.inside(price, pred, r_scale),
}

# 4) Çeyrek başına kapsama yüzdesi: 100 * mean(True/False)
frame = pd.DataFrame({
    "quarter": quarter,
    "cov_single": 100 * covered["single"],
    "cov_scale":  100 * covered["scale"],
})
cov_quarter = frame.groupby("quarter").agg(
    n=("cov_single", "size"),
    cov_single=("cov_single", "mean"),
    cov_scale=("cov_scale", "mean"),
)
```

---

## 8. Ölçek Modeli Çarpanı `k` ve `No comp. (OOF)` Nedir?

### A) Ölçek Modeli Çarpanı `k` (`2,0874`)

`k`, yan ölçek modelinin tahmin ettiği **beklenen ortalama hatayı (`s(x)`)**, **%90 kapsama sağlayan aralık yarı genişliğine (`r`)** çeviren conformal kalibrasyon çarpanıdır ([`notebooks/lib/interval.py`](../notebooks/lib/interval.py)):

- Formül: `r(x) = k * s(x) = 2,0874 * s(x)`
- **Neden gerekir?** `s(x)` aracın beklenen *ortalama* mutlak log hatasını tahmin eder (`E[|e| | x]`). Aralığın dönem içi ilanların yaklaşık %90'ını kapsaması için ortalama hata kadar değil, yaklaşık **2,09 katı** kadar pay gerekir (normal dağılım varsayımı yapmadan veriden ölçülür).
- **Nasıl hesaplanır?**
  1. Her kalibrasyon ilanında normalize skor hesaplanır: `u_i = |e_i| / s(x_i)` ("gerçek hata, beklenen hatanın kaç katı çıktı?").
  2. Tüm `u_i` skorları sıralanır ve `%90` sonlu örneklem conformal yüzdeliği (`ceil((n + 1) * 0.90)` sırası) alınır -> `k = 2,0874`.
- **Kısa örnek:**
  - Bol emsalli / kolay araç (`s = 0,05`): `r = 2,0874 * 0,05 = 0,104` -> yaklaşık `-%10 / +%11` aralık.
  - Emsalsiz / zor araç (`s = 0,12`): `r = 2,0874 * 0,12 = 0,250` -> yaklaşık `-%22 / +%28` aralık.

### B) `No comp. (OOF)` (Emsalsiz İlanlar, Kat Dışı)

Grafiklerde `No comp. (OOF)` / `Emsalsiz (OOF)` olarak geçen sütun, kat dışı değerlendirmede **kendi katı dışındaki 4 eğitim katında aynı araç modeli ve model yılından hiç emsali bulunmayan** ilanların alt kümesidir ([`notebooks/4_errors_and_interval.py`](../notebooks/4_errors_and_interval.py)):

1. Her ilan için `model + "|" + gb_year` hücresi kurulur.
2. `interval.other_fold_counts(cells, fold)` fonksiyonu, 5 katlı CV'de o ilanın kendi katı hariç kalan 4 eğitim katında aynı hücreden kaç ilan olduğunu sayar.
3. Sayım `0` çıkarsa (`comparables == 0`) ilan `No comp. (OOF)` grubuna girer.
4. Bu alt kümede eski tek pay kapsaması **%70,74** düzeyinde kalırken, `comparables = 0` bilgisini gören yeni ölçek modeli kapsamayı **%90,29** seviyesinde tutar. (`Forward (new)` ise zaman açısından ileri testteki `8.889` yeni ilanı gösterir.)

---

## 9. İsabet Olasılığı Güvenilirlik Eğrisi (`08-hit-reliability`)

Bu grafik (calibration / reliability diagram), modelin *"bu araç ±%10 yakınında isabet alır"* dediği olasılığın (`p_hit`) gerçekte ne sıklıkla tuttuğunu ölçer ([`notebooks/lib/interval.py`](../notebooks/lib/interval.py), [`tools/build_site_data.py`](../tools/build_site_data.py)).

### Algoritma (4 adım)

1. **İkili sonuç (`observed hit`) ve öngörü:** Her ilan için gerçek fiyat ile kat dışı tahmin arasındaki mutlak log hatası `log1p(0.10)` (= `0.09531`) sınırının altında mı diye bakılır (`hit = log_err <= np.log1p(0.10)`, yani TL cinsinden yaklaşık `-%9,1` ile `+%10,0` arası; `pred / 1.10 <= price <= 1.10 * pred`):
   - `hit_i = 1` (gerçekleşti) veya `0` (dışında kaldı).
   - Yanında modelin `p_within(sorted_scores, s_i)` üzerinden verdiği öngörü olasılığı (`p_hit_i`) konur. (Her dilimdeki `observed` değeri, o dilimdeki `100 * mean(hit)` ortalamasıdır.)
2. **10 eşit dilim (decile):** İlanlar `p_hit` değerine göre küçükten büyüğe sıralanıp 10 eşit adetli dilime ayrılır (`pd.qcut(rank, 10)`).
3. **Eğriyi çiz:** Her dilimin ortalama öngörülen olasılığı `X` eksenine, gerçekleşen isabet oranı `Y` eksenine konur ve mükemmel kalibrasyon çizgisi olan `y = x` kesikli köşegeniyle karşılaştırılır:
   - Noktalar **`y = x` üzerindeyse:** Model tam kalibredir (%80 dediğinde gerçekten ~%80 tutar).
   - Çizginin **üstündeyse:** İhtiyatlıdır (gerçekleşen oran, söylenenden daha yüksektir).
   - Çizginin **altındaysa:** İyimserdir (söylediği olasılık kadar sık tutmaz).
4. **Kalite ölçütü (Brier skill):** Herkese sabit ortalama `%78,3` diyen taban tahminin Brier skoruna göre ne kadar ayrıştırma/kalibrasyon kazancı sağladığı ölçülür (`Brier = 0.1493`, `%12,2` iyileşme).

### Kod ([`notebooks/lib/interval.py`](../notebooks/lib/interval.py))

```python
def reliability(p_hit, hit):
    p_hit, hit = np.asarray(p_hit, dtype=float), np.asarray(hit, dtype=bool).astype(float)
    decile = pd.qcut(pd.Series(p_hit).rank(method="first"), 10, labels=False).to_numpy()
    frame = pd.DataFrame({
        "decile": decile + 1,
        "shown": shown(p_hit),
        "predicted": 100 * p_hit,
        "observed": 100 * hit,
    })
    brier = float(np.mean((p_hit - hit) ** 2))
    constant = float(np.mean((hit.mean() - hit) ** 2))
    return {
        "mean_predicted": 100 * p_hit.mean(),
        "mean_observed": 100 * hit.mean(),
        "deciles": frame.groupby("decile")[["predicted", "observed"]].mean(),
        "brier": brier,
        "skill_pct": 100 * (1 - brier / constant),
        "by_shown": frame.groupby("shown").agg(n=("observed", "size"), observed=("observed", "mean")),
    }
```

### İki Eğrimiz Nasıl Okunur?

- **Kat dışı / OOF (yeşil eğri, 29.988 ilan):** Neredeyse birebir `y = x` köşegeni üstünde yürür (`%49,3 -> %51,4` ile `%96,3 -> %96,8` arası; genel ortalama öngörü **`%78,3`** vs gerçekleşen **`%78,3`**). Yani aynı dönemde verilen `"10'da N"` olasılığı dönem içi OOF'ta iyi kalibredir.
- **İleri test (turuncu eğri, 8.889 yeni ilan):** Genel olarak `y = x` çizgisinin birkaç puan altında kalır (ortalama öngörü **`%79,1`** vs gerçekleşen **`%75,1`**); tek ileri testte eğitim kümesinin kuruluşu, daha az eğitim verisi ve olası fiyat hareketi bir arada görülür. Buna rağmen sıralama gücü bozulmaz: en düşük dilimde `%50,7`'den en yüksek dilimde `%94,2`'ye düzgün biçimde yükselir.

---

## 10. 5.3 SHAP Şelalesi (Waterfall) Nasıl Yorumlanır?

5.3 bölümündeki şelale grafiği ([`reports/technical.tr.md`](../reports/technical.tr.md), [`notebooks/5_shap.py`](../notebooks/5_shap.py)), LightGBM'in tek bir araç için tahmin fiyatını taban değerden başlayarak adım adım nasıl kurduğunu gösterir.

### Örnek İlanın Seçimi ve Başlangıç Noktası
- **Neden bu araç (`BMW 520i Executive, 2016, 216.000 km`)?** Tam medyan mutlak hataya (`%4,68`) sahip temsilci ilan olduğu için otomatik seçilir. Açıklama, bu ilanı eğitimde hiç görmemiş kat modelinden (kat dışı TreeSHAP) üretilir.
- **Taban değer (`base_log = 14,2993`):** Modelin hiçbir özelliğe bakmadan, eğitim katındaki genel ortalama üzerinden başladığı başlangıç log fiyatıdır (`expm1(14,2993)` yaklaşık `₺1,62M`).

### Çubuklar Nasıl Okunur?
SHAP katkıları (`phi`) **log ölçekte toplanır**, TL fiyatta ise **çarpılır** (`factor = exp(phi)`):
- **Artı çubuklar (`phi > 0`):** Tahmini yukarı iter (`factor > 1`, ör. `+0,0916` -> `×1,096`, yani fiyat üzerinde `+%9,6` yukarı etki).
- **Eksi çubuklar (`phi < 0`):** Tahmini aşağı çeker (`factor < 1`, ör. `-0,0417` -> `×0,959`, yani `-%4,1` aşağı etki).

| Sıra | Öznitelik | İlan değeri | SHAP (`phi`, log) | Çarpan (`exp(phi)`) | Fiyattaki yön |
|---|---|---|---:|---:|---|
| 1 | `model_series` | `520i Executive` / `5 Serisi` | `+0,0916` | `×1,096` (`+%9,6`) | Orta pakete/piyasa ortalamasına göre 5 Serisi kimliği fiyatı yukarı çeker |
| 2 | `gb_mileage` | `216.000 km` | `-0,0417` | `×0,959` (`-%4,1`) | Yüksek kilometre tahmini aşağı çeker |
| 3 | `power_hp_val` | `163 hp` | `+0,0375` | `×1,038` (`+%3,8`) | Motor gücü ortalamanın üstünde olduğu için yukarı iter |
| 4 | `segment` | 5 Serisi segmenti | `+0,0201` | `×1,020` (`+%2,0`) | Üst segment primi |
| 5 | `door_painted` | Kapı boya bayrağı | `-0,0155` | `×0,985` (`-%1,5`) | Boya kaydı fiyatı hafif aşağı çeker |

- **Toplam hesap:** `14,2993 (taban) + 0,1301 (tüm katkıların toplamı, ×1,139 / +%13,9) = 14,4294` -> **`₺1.847.627`** tahmin (gerçek ilan fiyatı **`₺1.765.000`**, mutlak artık **`%4,68`**).

### Yorumlarken Dikkat Edilecek 2 Kural
1. **Nedensellik değil, model ayrıştırmasıdır:** *"Kapıyı boyasız yapsak fiyat tam +%1,5 artar"* demek değildir; eğitim katının ortalamasına kıyasla LightGBM'in tahmini neden `₺1,85M` kurduğunu gösterir.
2. **İlişkili özellikler krediyi paylaşabilir:** Yaş, kilometre ve model adı birbirine bağlı olduğundan, bu çubukların arasındaki pay dağılımı (örneğin 2016 yaşın etkisi ile 216 bin km'nin payı) modele özgüdür; ikisinin birleşik etkisi daha kararlıdır.

---

## 11. Brier Skoru ve Brier İyileşmesi (Skill Score) Nedir?

**Brier skoru**, bir modelin verdiği olasılık tahminlerinin (`0` ile `1` arası) gerçekleşen ikili sonuçlarla (`0` veya `1`) ne kadar örtüştüğünü ölçen **ortalama kareli hatadır (probability MSE)** ([`notebooks/lib/interval.py`](../notebooks/lib/interval.py)):

- `Brier = mean((p_i - y_i)^2)`
  - `p_i`: Modelin i. ilan için verdiği `±%10` isabet olasılığı (ör. `0,85`)
  - `y_i`: Gerçekten `±%10` içine girdiyse `1`, girmediyse `0`
- **Küçük olması iyidir:** `0` kusursuz tahmin, `0,25` ise kör %50 yazı-tura tahminidir. Hem **kalibrasyonu** (olasılıklar doğru mu) hem **ayrıştırmayı** (kolay ve zor araçları ayırabiliyor mu) birlikte ölçer.

### Brier İyileşmesi (Brier Skill Score, `%12,2`)

Brier skoru tek başına bağlama göre değişir; çünkü genel isabet oranı zaten `%78,3` ise herkese körü körüne *"olasılık %78,3"* diyen sabit bir taban bile yaklaşık `p * (1 - p) ≈ 0,170` Brier skoru alır. **Brier Skill Score (BSS)**, modelimizin bu sabit tabana göre Brier hatasını yüzde kaç azalttığını ölçer:

- `skill_pct = 100 * (1 - brier_model / brier_constant)`
  - `> 0`: Sabit tabandan daha iyi (araçlar arası risk farkını yakalıyor).
  - `= 0`: Sabit tahminle aynı.
  - `< 0`: Sabit tahminden kötü.
- **Bizim sonuçlarımız:** `Brier = 0,1493` (sabit taban `~0,170` üzerinde **`%12,2`** iyileşme).

```python
brier = float(np.mean((p_hit - hit) ** 2))
constant = float(np.mean((hit.mean() - hit) ** 2))
skill_pct = 100 * (1 - brier / constant)
```

---

## 12. %95 Küme Bootstrap (`[0,10, 0,26]`) Nasıl Hesaplanır?

İleri testte `2026-06-27` taramasında ilk kez görülen **aynı `8.889` yeni ilan** üzerinde iki modelin MAPE farkı (`6,78 - 6,60 = +0,181` puan) ölçülür. Bu farkın örnekleme belirsizliğini hesaplamak için tek tek ilanlar değil, test kümesindeki **`568` araç modeli kümesi (`test["model"]`)** yerine koyarak yeniden örneklenir ([`notebooks/lib/forward.py`](../notebooks/lib/forward.py#L83-L94), [`notebooks/4_errors_and_interval.py`](../notebooks/4_errors_and_interval.py#L831-L855)).

### Adım Adım Hesap ve `0,10` ile `0,26`'nın Kaynağı

1. **Eşli iki hata dizisi kurulur (`n = 8.889` ilan):**
   - `fwd_ape`: `2026-03-21` taraması dahil önceki taramalarla eğitilmiş ileri test modelinin yüzde hatası (ortalama `%6,78`).
   - `oof_same_ape`: Tüm 4 taramayla kurulmuş OOF modelinin **aynı `8.889` ilandaki** yüzde hatası (ortalama `%6,60`).
2. **Araç modeli kümesine göre gruplanır (`568` küme):** Aynı modeldeki ilanlar birbirinden bağımsız olmadığı için her araç modelinin ilan sayısı (`per_group`) ile iki dizinin toplam hataları çıkarılır.
3. **`1.000` kez küme çekilişi yapılır (`seed = 42`):** Her çekilişte `568` araç modeli arasından **yerine koyarak** `568` küme seçilir (`multinomial` dağılımı; bazı modeller `0` kez, bazıları `1, 2, 3...` kez ağırlık alır). Aynı küme ağırlıklarıyla her iki modelin ağırlıklı MAPE'si hesaplanıp fark alınır (`diff_b = fwd_b - oof_b`). İlk 5 gerçek çekiliş:
   - `b = 1`: `7,058 - 6,838 = +0,2202` puan
   - `b = 2`: `6,793 - 6,549 = +0,2436` puan
   - `b = 3`: `7,140 - 6,913 = +0,2266` puan
   - `b = 4`: `6,948 - 6,718 = +0,2298` puan
   - `b = 5`: `6,713 - 6,543 = +0,1703` puan
4. **Sıralama ve alt/üst `%2,5` kesimi (`[0,10, 0,26]`):** `1.000` çekilişten çıkan farklar küçükten büyüğe dizilir:
   - En küçük çekiliş: **`0,0625`**
   - Alttan 25 çekiliş (`%2,5`) atılır -> `2,5.` yüzdelik = **`0,1013`** -> yuvarlanınca **`0,10`**
   - Ortanca (medyan): **`0,1794`**
   - Üstten 25 çekiliş (`%2,5`) atılır -> `97,5.` yüzdelik = **`0,2584`** -> yuvarlanınca **`0,26`**
   - En büyük çekiliş: **`0,3164`**

Sonuçta `1.000` küme çekilişinin ortadaki `%95`'lik yayılım bandı **`[0,10, 0,26]`** puan olur.

### Kod ([`notebooks/lib/forward.py`](../notebooks/lib/forward.py) & [`tools/build_site_data.py`](../tools/build_site_data.py))

```python
def cluster_bootstrap(groups, values, n_boot, seed):
    _, inverse = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    n_groups = inverse.max() + 1
    per_group = np.bincount(inverse).astype(float)
    sums = [np.bincount(inverse, weights=np.asarray(v, dtype=float)) for v in values]
    weights = np.random.default_rng(seed).multinomial(
        n_groups, np.full(n_groups, 1 / n_groups), size=n_boot
    )
    return np.column_stack([(weights @ total) / (weights @ per_group) for total in sums])

# Çağrılışı:
draws = forward.cluster_bootstrap(test["model"], [fwd_ape, oof_same_ape], n_boot=1000, seed=42)
diff_draws = draws[:, 0] - draws[:, 1]
ci = [np.percentile(diff_draws, 2.5), np.percentile(diff_draws, 97.5)]  # [0.1013, 0.2584] -> [0.10, 0.26]
```

**Sınır notu:** Bu aralık yalnızca test kümesindeki araç modeli kümelerinin örneklenmesinden doğan belirsizliği ölçer; modeli `1.000` kez yeniden eğitmenin oynaklığını içermez. Aynı yöntem tekrarlandığında kurulan aralıkların uzun vadede `%95`'inin gerçek farkı kapsaması beklenir.

---

## 13. İsabet Olasılığı (`%79,1`), `k = 2,0874` Çarpanı ve İç İçe CV: Sezgisel ve Mülakat Özeti

Bu bölüm, §2'deki formüllerin normal (TL) ölçekteki sezgisel karşılığını, `s_i` / `s_j` ayrımını, `k = 2,0874` hesabını ve iç içe CV akışını düz Türkçe ile özetler ([`notebooks/lib/interval.py`](../notebooks/lib/interval.py), [`notebooks/4_errors_and_interval.py`](../notebooks/4_errors_and_interval.py)).

### A) `s_i` ile `s_j` farkı ve normal (TL) ölçekte `cut_i` mantığı

- **`s_j` ve `s_i` aynı ölçek modelinin çıktısıdır:** `j` geçmişte gerçek fiyatını bildiğimiz kalibrasyon araçlarını (`29.988` araç), `i` ise yeni gelen ve puanladığımız aracı gösterir.
- **Geçmiş oran listesi (`sorted_scores`):** Geçmişteki her `j` aracı için `skor_j = |gerçek_j - tahmin_j| / s_j` (*"gerçek hata, beklenen hatanın kaç katı çıktı?"*) hesaplanıp küçükten büyüğe dizilir.
- **Yeni aracın ±%10 barajı (`cut_i`):**
  - **Normal (TL) ölçeğinde olsaydı:** `s_i` beklenen TL hata, ±%10 tolerans `0,10 * tahmin_i` olurdu; dolayısıyla `cut_i = (0,10 * tahmin_i) / s_i`. Örneğin `1.500.000 TL` tahminli bir araçta ±%10 tolerans `150.000 TL`'dir. Emsali bol araçta `s_i = 75.000 TL` ise `cut_i = 150.000 / 75.000 = 2,0`; nadir/eski araçta `s_i = 180.000 TL` ise `cut_i = 150.000 / 180.000 = 0,83` çıkar.
  - **Projedeki gerçek (log) ölçekte:** `s_i` zaten oransal hata gibi davrandığı için `tahmin_i` pay ve paydadan sadeleşir ve `cut_i = log1p(0,10) / s_i` (yaklaşık `0,0953 / s_i`) olur.
  - **Tek cümlelik anlam:** *"Bize tanınan ±%10 tolerans, bu araç için beklediğimiz tipik hatanın kaç katı?"*

### B) `cut_i` sayısından olasılığa (`p_i`), `"10'da N"` puanına ve `%79,1` ortalamasına geçiş

Hiçbir normal dağılım / çan eğrisi varsayımı yapılmaz; geçmişteki sıralı `sorted_scores` listesinde `cut_i` değerinden küçük veya eşit kaç araç olduğuna bakılıp toplam araç sayısına bölünür (`np.searchsorted(sorted_scores, cut_i, side="right") / N`).

10 araçlık oyuncak liste örneği: `[0.20, 0.35, 0.50, 0.70, 0.80, 0.95, 1.20, 1.55, 1.90, 2.40]`

- `cut_i = 2,0` olan temiz araç listede **9** aracı geçer -> `p_i = 9 / 10 = %90`.
- `cut_i = 0,83` olan nadir araç listede **5** aracı geçer -> `p_i = 5 / 10 = %50`.
- **`"10'da N"` gösterimi:** `N = min(floor(10 * p_i), 9)` (örneğin `%88` -> `10'da 8`, `%96` -> `10'da 9`; `%100` çıksa bile `10'da 9` ile tavanlanır).
- **İleri testteki `%79,1` (`mean_predicted`):** `2026-06-27` taramasındaki `8.889` yeni ilanın her biri için hesaplanan bu `p_i` olasılıklarının ortalaması `%79,1`'dir; aynı `8.889` ilanda gerçekte log-simetrik ±%10 içine düşenlerin oranı (`mean_observed`) ise `%75,1`'dir (model yeni taramada ortalama 4 puan iyimser kalır).

### C) `k = 2,0874` (~2,09) çarpanı nedir ve nasıl hesaplanır?

`k = 2,0874`, `"10'da N"` ile **aynı sıralı listeden** (`sorted_scores`) gelir; sadece soru ters yönden sorulur:

- **`"10'da N"` sorusu:** *"Barajım `cut_i`, geçmiş ilanların yüzde kaçı bunun altında?"* -> sonuç bir yüzde (`p_i`).
- **`k = 2,09` sorusu:** *"Geçmiş ilanların **%90'ını** içine almak için beklenen hatanın (`s_i`) kaç katını almam lazım?"* -> sonuç **`k = 2,0874`**.

`29.988` sıralı skor içinde sonlu örneklem conformal sırası `ceil((29.988 + 1) * 0,90) = 26.991`'inci sıradaki değer **`2,0874`**'tür. Yani geçmiş araçların %90'ında gerçek hata, ölçek modelinin beklediği hatanın en fazla `2,09` katı olmuştur. Yeni ilanda %90 aralık yarı genişliği `r_i = 2,0874 * s_i` olarak kurulur (`expm1(log1p(tahmin) ± r_i)`).

### D) İç içe CV'de dış CV ve iç CV neyi hesaplar? Sonunda ortalama mı alınır?

5 katlı (`1, 2, 3, 4, 5`) çapraz kalibrasyonda örneğin **Kat 1** puanlanırken Kat 1 tamamen kilitlenir:

- **Dış CV (`nested_scale`):** Kat 1'i ayırır; kalan **Kat 2, 3, 4, 5** ile bir ölçek modeli eğitip **Kat 1'in kendi `s_i` tahminlerini** üretir.
- **İç CV (`cross_scale`):** Kat 1'e verilecek `k` çarpanı ve `sorted_scores` listesini bulmak için **Kat 2, 3, 4, 5** kendi içinde **4'lü iç CV** yapar (`3,4,5 -> 2`, `2,4,5 -> 3`, `2,3,5 -> 4`, `2,3,4 -> 5`; toplam `5 x 4 = 20` küçük model). Böylece hiçbir kat kendi eğitim hatasını kendi ölçek modeline bölerek ezberlemez. Bu 4 parçadan gelen temiz skorların 90. yüzdeliği Kat 1'in `k` çarpanı, tamamı da Kat 1'in `p_i` listesi olur.
- **Sonunda 5 katın `k` ortalaması mı alınır? Hayır:**
  - **Rapor metriklerinde (`%90,1` kapsama, `%78,3` isabet):** Her kat kendi iç CV'sinden çıkan `k` ve `p_i` ile puanlanır; 5 kat alt alta birleştirilip `29.988` ilanın tamamı üzerinden tek seferde ölçülür.
  - **Canlı sitede kullanılan `k = 2,0874` ve `sorted_scores`:** 5 ayrı `k`'nın ortalaması değil, dış CV'den her ilan için kendi katını görmeden üretilmiş **`29.988` temiz `gerçek hata / s` skorunun** tek havuzda birleştirilip sıralanmasından elde edilen doğrudan **90. yüzdeliktir** (`conformal_quantile(scale["scores"])`). Canlıdaki ölçek modeli (`fit_scale_all`) ise yeni araçlara `s_i` üretmek için tüm `29.988` ilanın OOF hatalarıyla eğitilir.

### E) Mülakat için 30 saniyelik 3 cümlelik özet

1. **Ölçek modeli:** *"Tek bir fiyat vermek yerine ikinci bir küçük model kurup her araç için beklenen hatayı tahmin ettim; emsali bol araçta düşük, eski ve nadir araçta yüksek çıkıyor."*
2. **`k = 2,09` ve `"10'da N"`:** *"Geçmiş araçlarda `gerçek hata / beklenen hata` oranlarını sıraladım. Geçmişin %90'ını içine alan sınır 2,09 çıktı; yeni aracın beklenen hatasını 2,09 ile çarpıp araca özel %90 fiyat aralığı kurdum. Aynı listede ±%10 toleransın beklenen hataya oranının geçmişte kaç ilanı geçtiğini de '10'da N' güven puanı yaptım; yani normal dağılım varsayımı yok."*
3. **Sızıntı sorulursa:** *"İç içe çapraz doğrulama kullandım: değerlendirmede bir ilanı puanlarken ne fiyat modeli, ne hata ölçek modeli, ne de 2,09 kalibrasyonu o ilanın bulunduğu katı gördü."*
