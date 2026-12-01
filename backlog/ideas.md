# Açık fikirler · Ideas outside the plan

Mevcut defter ve rapor kapsamının dışında bırakılan, ileride ele alınabilecek geliştirme fikirleri.
Future improvements intentionally left outside the current notebook and report scope.

- **Araç kataloğu / Vehicle reference catalog:** Marka, seri, araç modeli, model yılı ve donanıma göre yakıt (gerçek vs hafif hibrit), motor gücü/hacmi ve kasa tipini veren sabit referans tablosu; satıcı kaynaklı tutarsızlıkları giderir ([docs/notebook-weaknesses.md](../docs/notebook-weaknesses.md)).
- **Tahmin formu model adı otomatik tamamlama / Predictor model-name autocomplete:** Site tarafındaki tahmin formunda eğitimdeki araç modeli adlarından öneri sunmak; yazım farkı yüzünden emsal sayısının sıfıra düşüp aralığın gereksiz genişlemesini önler (`sadik-portfolio` tarafı).
- **Conformalized Quantile Regression (CQR):** Parametrik ölçek modeli yerine nicelik regresyonu tabanlı dağılımdan bağımsız ilan bazlı tahmin aralıklarının denenmesi.
- **Tazelik ve hacim ayrımı + endeksle düzeltilmiş hedef / Freshness vs volume split + index-adjusted target:** İleri testte eşit örneklem boyutunda kayan ve genişleyen pencere karşılaştırması ve dönemsel piyasa seviyesi düzeltmesi.
- **SHAP etkileşimleri / SHAP interactions and ALE curves:** Yaş, kilometre ve hasar çiftleri arasındaki ikinci dereceden etkileşim katkılarının ayrıştırılması.
