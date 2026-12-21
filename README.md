# ThyroidAI | FET312 Derin Öğrenme Final Projesi

**Soru:** B-mode tiroid ultrason görüntülerindeki nodüllerin benign (0) / malign (1) sınıflandırılmasında ImageNet ön eğitimli ResNet18, sıfırdan tasarlanmış CNN'e ve basit baseline'a göre nasıl bir performans sağlar?



## Başlangıç
- `docs/EXPERIMENT_PROTOCOL.md`: yönerge, veri ve karşılaştırma protokolü
- `configs/experiment.yaml`: başlangıç hiperparametreleri (pilotla doğrulanacak)
- `docs/DATA_GOVERNANCE.md`: izin, gizlilik ve veri edinme
- [Baseline dalının görevleri ve deney ayarları](docs/baseline/BILINMESI_GEREKENLER.md)
- [Ortak deney ve teslim planı](https://github.com/yusa447/ThyroidAI/blob/main/docs/FET312_DENEY_VE_TESLIM_PLANI.md)



Kaynak: https://huggingface.co/datasets/VNPT-AI/ThyroidXL ; https://github.com/VNPT-AI-Official/ThyroidXL ; MICCAI 2025 DOI 10.1007/978-3-032-05182-0_60.
Veri ve ağırlıklar bu depoya eklenmez; erişim koşulları için resmi depoya başvurun. Kod, rapor ve toplu sonuçlar ayrı tutulur.

## Baseline · Eğitim ve doğrulama

Yetkili ThyroidXL kopyası `data/raw/ThyroidXL` altında olmalı. Model B ile aynı sabit veri revizyonu ve hasta ayrımı denetlenir. Baseline CPU’da çalışır. Eğitim kümesinde çoğunluk sınıfı, ayrıca 32×32 gri ton piksel vektörleri üzerinde lojistik regresyon eğitilir. `C` doğrulama Macro-F1’i ile seçilir.

```powershell
$env:PYTHONPATH = "src"
& .\.venv\Scripts\python.exe -m pip install -r requirements-baseline.txt
& .\.venv\Scripts\python.exe -m thyroidai.train_baseline --output runs/baseline-validation
```

`metrics.json` çoğunluk sonucu, her C adayı, seçilen C ve üç raporlama seed’inin doğrulama sonuçlarını içerir. `logistic-*.joblib` dosyaları yerelde tutulur. L-BFGS bu ayarlarda deterministiktir. Üç seed’in sonuçları aynıysa standart sapma sıfır olarak raporlanır. Son test ortak final aşamasında yapılır.

[Baseline notebook](notebooks/YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_1.ipynb)

## Ortak final test için tahmin dosyası

Ekip Model A ve baseline ayarlarını kilitlediğinde, yetkili ThyroidXL kopyasındaki aynı revizyonun resmî test bölümüyle bu komutu bir kez çalıştır. Komut, doğrulamada seçilen lojistik regresyonun seed 42 kaydını kullanır ve modelin eğitimde fit edilen scaler’ını yeniden kullanır. Sadece ortak değerlendiricinin okuyacağı tahminleri yazar.

```powershell
$env:PYTHONPATH = "src"
& .\.venv\Scripts\python.exe -m thyroidai.predict_baseline --final-test --training-run runs/baseline-validation --output runs/final-inputs/logistic.csv
```

`runs/final-inputs/logistic.csv` yerel kalsın. Çoğunluk sınıfı sonucunu ortak değerlendirici hesaplar. [Ortak test kılavuzu](https://github.com/yusa447/ThyroidAI/blob/model-b/docs/model-b/ORTAK_TEST.md)
