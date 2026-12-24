# ThyroidAI ortak test değerlendiricisi

## Şimdi yapılacak kontrol

Model B’nin 9 final koşusunun tamamlanma kayıtları 17 Aralık 2026’da paylaşılan PowerShell çıktısıyla eşleşiyor.

| Seed | B1 seçilen / biten epoch | B2 seçilen / biten epoch | B3 seçilen / biten epoch |
| ---: | ---: | ---: | ---: |
| 42 | 3 / 3 | 6 / 10 | 11 / 12 |
| 123 | 3 / 3 | 1 / 5 | 11 / 12 |
| 2026 | 3 / 3 | 4 / 8 | 10 / 12 |

Değerlendirici, Windows’ta B2’nin tamamlanan `b2-42-retry` ve `b2-2026-retry` klasörlerini kullanır. Şu komut dokuz checkpoint’i CPU’ya güvenli tensor yükleme moduyla açar. Ayrıca mimariyle ağırlıkların uyumunu, doğrulama geçmişindeki en iyi epoch’u, geliştirme manifestini, kayıtlı ayarları ve B2/B3’ün aynı seed’deki B1 ağırlığından başladığını doğrular. Komut test verisi gerektirmez.

```powershell
$env:PYTHONPATH = "src"
& .\.venv\Scripts\python.exe -m thyroidai.evaluate --verify-b
```

## Model A ve baseline için tahmin sözleşmesi

A ve lojistik regresyonun eğitimini ve doğrulama seçimini tamamla. Ayarları, checkpoint’leri ve kod sürümlerini kilitle. Model A için üç seed’in, lojistik regresyon için seçilen yapılandırmanın tek final çıkarımında ürettiği CSV’leri yerelde örneğin `runs/final-inputs/` altına koy.

| Dosya | Kaynak |
| --- | --- |
| `a-42.csv`, `a-123.csv`, `a-2026.csv` | Model A’nın doğrulamada seçilen checkpoint’leri |
| `logistic.csv` | Doğrulamada seçilen lojistik regresyon, eğitimde fit edilen scaler ile |

Başlık `file,prediction,probability_malignant`. `file`, ortak `read_samples(root, labels, split="test")` işlevinin döndürdüğü test görüntüsü yoludur. Her görüntüye bir satır, tahmin 0 veya 1, malign olasılığı 0 ile 1 arasında. Gerçek etiketleri CSV’ye ekleme. CNN’de argmax kullan, lojistik regresyonda seçilen modelin karar kuralını koru. Çıkarımda ortak deterministik test işleme adımlarını uygula. CSV sırası serbest, değerlendirici görüntü kimliğine göre eşleştirir. Çoğunluk sınıfı baseline’ı geliştirme verisinin eğitim bölümünden ortak değerlendirici hesaplar. Lojistik regresyonun CSV komutu `baseline` dalının [README dosyasında](https://github.com/yusa447/ThyroidAI/blob/baseline/README.md#ortak-final-test-için-tahmin-dosyası). Sonra ortak değerlendirme için `model-b` dalına dön.

## Ekip ayarları kilitledikten sonra

Yetkili ThyroidXL veri setinin **aynı revizyonundaki** resmî `test/images/` ve `test/test_annotations.json` dosyalarını yerel veri kökünde hazırla. Geliştirme kısmı, `.thyroidxl_revision` ve üç seed’e ait B checkpoint’leri yerelde bulunmalı. A ve lojistik regresyon CSV’lerini aynı resmî bölümde oluştur. Ortak komut, geliştirme manifestini, resmî testteki 2.094 görüntü ve 739 hastayı, hasta/dosya adı kesişimini ve geliştirme–test arasındaki birebir dosya hash çakışmalarını denetler. Proje planındaki benzer görüntü ve görüntü üstü işaret incelemeleri ayrıca belgelenir. Gerçek test arşiviyle uyumluluk ilk yetkili çalıştırmada doğrulanacaktır.

```powershell
$env:PYTHONPATH = "src"
& .\.venv\Scripts\python.exe -m thyroidai.evaluate --final-test --predictions-root runs/final-inputs --output runs/official-test
```

Komut B1/B2/B3 için dokuz checkpoint’in her birinde bir test çıkarımı yapar. A ve lojistik regresyonun hazır tahminlerini aynı ölçümden geçirir. `metrics.json` her koşu için Macro-F1, doğruluk, dengeli doğruluk, malign precision/recall, özgüllük, ROC-AUC ve karışıklık matrisi içerir. Matris satırları gerçek etiketler, sütunları tahminler ve sıra `[0, 1]`. Üç seed için ortalama ± örnek SS, tek koşulu deterministik baseline için tek ölçüm raporlanır. Karışıklık matrisi ve hata analizini aynı test tahminlerinden üret. Model A ve baseline parametre sayıları, validation skorları ve eğitim süreleri kendi koşu kayıtlarından ortak rapor tablosuna eklenir.

Test verileri ve örnek bazlı tahminler yerel kalır. `runs/official-test/` altındaki CSV’ler yerel hata analizi içindir. Proje ekibiyle toplu ölçümleri ve izinli grafikleri paylaş. [Ortak deney ve teslim planı](https://github.com/yusa447/ThyroidAI/blob/main/docs/FET312_DENEY_VE_TESLIM_PLANI.md)
