# ThyroidAI · Model B sunum notları

17 Aralık 2026 · Tamamlanan doğrulama koşuları · [Deney günlüğü](DENEY_GUNLUGU.md)

## Slayt akışı ve konuşma metni

| Slayt | Gösterilecekler | Konuşma notu |
| --- | --- | --- |
| 1. Araştırma sorusu | Tek soru ve sınıflar | “Tiroid ultrasonunda benign ve malign nodülleri ayırırken, ImageNet ön eğitimli ResNet-18’i ne kadar açmamız gerektiğini araştırdık. B1, B2 ve B3 senaryolarını aynı doğrulama verisiyle karşılaştırdık.” |
| 2. Veri ve hasta bazlı bölme | Eğitim 7.633 görüntü / 2.684 hasta, doğrulama 1.908 / 670, resmî test 2.094 görüntü | “Aynı hastanın görüntülerini tek bölümde tuttuk. Eğitimde 1.986, doğrulamada 503 malign görüntü var. Resmî test final değerlendirmesine ayrıldı.” |
| 3. Model ve deney düzeni | B1/B2/B3 tablosu, aynı B1 başlangıcı | “B1 yalnız sınıflandırma başlığını eğitir. B2 son bloğu da açar. B3 tüm ağı açar. Her tohumda B2 ve B3 aynı B1 checkpoint’inden başlar. En iyi epoch’u doğrulama Macro-F1’ine göre seçtik.” |
| 4. Eğitim eğrileri | Seed 42 eğrileri ana slaytta, seed 123 ve 2026 eklerde | “Kesikli çizgi, seçtiğimiz epoch. Seed 42’de B2’de eğitim skoru artmaya devam ederken doğrulama skoru 6. epoch’taki zirvenin altına indi. Bu yüzden doğrulamada seçilen ağırlıkları sakladık.” |
| 5. Doğrulama karşılaştırması | Karşılaştırma grafiği ve aşağıdaki tablo | “Üç seed’de de B3, doğrulama Macro-F1’inde önde. B3 ortalama 0,8038 Macro-F1 ile B2’nin 0,7670 ortalamasını geçti.” |
| 6. Final değerlendirmesi | Üç tohumun ortalama ± SS tablosu, ortak test ve hata analizi | Model A sonuçlarını, ortak resmî test tablosunu ve seçilen A/B için karışıklık matrislerini final değerlendirmesinden sonra ekle. Baseline doğrulama sonuçları ortak rapor taslağında hazır. |

## Model B yapılandırması

| Senaryo | Eğitilen katmanlar | Eğitilebilir / toplam parametre | Başlık / omurga LR | Epoch üst sınırı |
| --- | --- | ---: | --- | --- |
| B1 | `fc` | 1.026 / 11.177.538 | 1e-3 / — | 3 |
| B2 | `layer4` ve `fc` | 8.394.754 / 11.177.538 | 3e-4 / 1e-4 | B1 sonrası 12 |
| B3 | Tüm ağ | 11.177.538 / 11.177.538 | 1e-4 / 1e-5 | B1 sonrası 12 |

Ortak ayarlar ResNet-18, torchvision `IMAGENET1K_V1`, 224×224 girdi, batch 16, AMP, AdamW ve ağırlıklı çapraz entropi. Tohumlar 42, 123 ve 2026. Donanım RTX 3050 Laptop GPU. B2 ve B3 eğitim maliyetini raporlarken ortak B1 aşamasını da hesaba kat.

## Sunumda kullanılacak doğrulama tablosu

| Seed | Senaryo | Seçilen epoch | Macro-F1 | Doğruluk | Malign duyarlılığı |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | B1 | 3 | 0,6415 | %69,44 | %58,85 |
| 42 | B2 | 6 | 0,7965 | %84,28 | %69,38 |
| 42 | B3 | 11 | 0,8033 | %84,38 | %73,96 |
| 123 | B1 | 3 | 0,6069 | %64,15 | %65,41 |
| 123 | B2 | 1 | 0,7291 | %76,83 | %73,56 |
| 123 | B3 | 11 | 0,8089 | %84,22 | %80,52 |
| 2026 | B1 | 3 | 0,5942 | %61,06 | %77,73 |
| 2026 | B2 | 4 | 0,7753 | %81,76 | %72,76 |
| 2026 | B3 | 10 | 0,7993 | %84,33 | %71,17 |

### Üç seed ortalaması

| Model | Macro-F1 (ort. ± SS) | Doğruluk (ort. ± SS) | Malign duyarlılığı (ort. ± SS) |
| --- | ---: | ---: | ---: |
| B1 | 0,6142 ± 0,0245 | %64,88 ± 4,24 yp | %67,33 ± 9,59 yp |
| B2 | 0,7670 ± 0,0344 | %80,96 ± 3,79 yp | %71,90 ± 2,22 yp |
| B3 | 0,8038 ± 0,0048 | %84,31 ± 0,08 yp | %75,22 ± 4,80 yp |

B3, üç seed’in tamamında Macro-F1’de önde. B2’ye göre fark seed 42’de 0,0068, seed 123’te 0,0798, seed 2026’da 0,0240. Ortalama fark **0,0369 Macro-F1**. Seed 2026’da malign duyarlılığı B2’de %72,76, B3’te %71,17. B3’ün üç seed ortalamasında malign duyarlılığı daha yüksek. SS, örnek standart sapmasıdır (n=3). yp, yüzde puandır.

## Baseline karşılaştırması

Lojistik regresyonda C=0,1 seçildi. Çoğunluk sınıfına göre doğrulama Macro-F1 0,4241’den 0,6100’a çıktı ve malign duyarlılığı %0’dan %59,44’e yükseldi. C denemeleri, konuşma metni ve Baseline/A/B ortak rapor tablosu [SONUCLAR_VE_SUNUM.md](https://github.com/yusa447/ThyroidAI/blob/baseline/docs/baseline/SONUCLAR_VE_SUNUM.md) dosyasında.

## Sunum görselleri

| Dosya | Kullanım |
| --- | --- |
| [ThyroidAI_Dogrulama_Karsilastirmasi.svg](figures/ThyroidAI_Dogrulama_Karsilastirmasi.svg) | Doğrulama sonuç slaydı. Seçilen epoch’lardaki Macro-F1, doğruluk ve malign duyarlılığı. |
| [ThyroidAI_Seed42_Egitim_Egrileri.svg](figures/ThyroidAI_Seed42_Egitim_Egrileri.svg) | Ana eğitim slaydı. B1, B2 ve B3 eğitim/doğrulama kaybı ve Macro-F1. |
| [ThyroidAI_Seed123_Egitim_Egrileri.svg](figures/ThyroidAI_Seed123_Egitim_Egrileri.svg) | Ek slayt. Üç senaryo ve seçilen epoch’lar. |
| [ThyroidAI_Seed2026_Egitim_Egrileri.svg](figures/ThyroidAI_Seed2026_Egitim_Egrileri.svg) | Ek slayt. Üç senaryonun eğitim ve doğrulama eğrileri. |
| [Final test ve hata analizi](../final/FINAL_TEST_VE_HATA_ANALIZI.md) | Resmî test karşılaştırması, hasta düzeyi özet ve Model A vs B3 hata analizi. |

## Soru gelirse

- **Neden Macro-F1?** İki sınıfa eşit ağırlık verir. Doğrulamada her görüntüye benign diyen bir model %73,64 doğruluk alır. Bu yüzden doğruluğu Macro-F1 ve malign duyarlılığıyla birlikte yorumladık.
- **Neden en son epoch yerine seçilen epoch?** Checkpoint seçimini en yüksek doğrulama Macro-F1’i belirler. Örneğin seed 42 B2’de 6. epoch 0,7965, son epoch 0,7612 verdi.
- **B3 en iyi model mi?** B3, üç seed’in doğrulamasında Macro-F1’de önde. Model B ailesinde B3’ü seçtik. Genelleme sonucunu resmî test tamamlanınca raporlayacağız.
- **Genellenebilirlik sınırı nedir?** Tohumlar arasındaki dalgalanmayı örnek standart sapmasıyla raporladık. ThyroidXL’in toplandığı tek merkez ve cihaz, başka merkezlere genelleme konusunda sınırlılık oluşturuyor.

## Teslim öncesi eklenecek sonuçlar

- Baseline ve Model A ile ortak resmî test karşılaştırması. En az Macro-F1 ve doğruluk, ayrıca malign duyarlılığı ve seçilen checkpoint’lerin eğitim maliyeti.
- En iyi A ve doğrulamada seçilen B için karışıklık matrisi ve aynı test tahminlerinden hata analizi. Görsel örneklerin kullanımı veri izinleri kapsamında değerlendirilir.
- Son PDF ve en fazla 10 dakikalık sunum videosu. Ayrıntılar [ortak teslim planında](https://github.com/yusa447/ThyroidAI/blob/main/docs/FET312_DENEY_VE_TESLIM_PLANI.md).
