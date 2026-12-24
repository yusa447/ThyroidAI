# ThyroidAI · Baseline sonuçları ve sunum notları

21 Aralık 2026 · Ortak hasta bazlı doğrulama · [Deney ayarları](BILINMESI_GEREKENLER.md)

Eğitimde 7.633 ve doğrulamada 1.908 ThyroidXL görüntüsü kullanıldı. Eğitim kümesinde 5.647 benign ve 1.986 malign, doğrulamada 1.405 benign ve 503 malign görüntü var. Koşu, Model B ile aynı geliştirme manifestini doğruladı. Lojistik regresyon 224×224 ortak letterbox girdisinden 32×32 gri tonlu piksel vektörü çıkardı. StandardScaler ve dengeli sınıf ağırlıklı L-BFGS lojistik regresyon yalnız eğitim kümesinde fit edildi. Ölçümler Windows CPU ve scikit-learn 1.9.1 ortamından.

## C seçimi

| C | Doğrulama Macro-F1 | Doğruluk | Malign duyarlılığı | Fit (sn) | İterasyon | Yakınsama |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **0,1** | **0,6100** | **%65,57** | **%59,44** | 2,53 | 319 | Uyarı yok |
| 1 | 0,6042 | %65,09 | %58,25 | 4,27 | 679 | Uyarı yok |
| 10 | 0,5915 | %63,84 | %56,86 | 6,74 | 1.000 | İterasyon sınırına ulaştı |

**C=0,1** en yüksek doğrulama Macro-F1 değerine sahip olduğu için seçildi. Bu aday denenen ayarlar içinde en güçlü L2 düzenlileştirmeyi kullandı. C=10 satırı, iterasyon sınırına ulaşıldığı andaki ölçümdür. Arama seed 42’de yapıldı. Seçilen C ile 42, 123 ve 2026 seed’lerinde doğrulama metrikleri eşit çıktı.

## Ortak rapor tablosu · Doğrulama ve final test alanları

| Yöntem | Eğitilebilir parametre | Dondurulan katmanlar | Eğitim bütçesi | Val Macro-F1 | Val doğruluk | Val malign duyarlılığı | Resmî test Macro-F1 | Resmî test doğruluk | Resmî test malign duyarlılığı |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| Çoğunluk sınıfı | 0 | Uygulanmaz | Eğitim etiketi sayımı | 0,4241 | %73,64 | %0,00 | Bekliyor | Bekliyor | Bekliyor |
| Lojistik regresyon (C=0,1) | 1.025 | Uygulanmaz | 319 iterasyon · 2,08 ± 0,21 sn CPU fit | 0,6100 ± 0,0000 | %65,57 ± 0,00 yp | %59,44 ± 0,00 yp | Bekliyor | Bekliyor | Bekliyor |
| Model A | Bekliyor | Bekliyor | Bekliyor | Bekliyor | Bekliyor | Bekliyor | Bekliyor | Bekliyor | Bekliyor |
| B1 | 1.026 | ResNet-18 omurgası | 3 epoch | 0,6142 ± 0,0245 | %64,88 ± 4,24 yp | %67,33 ± 9,59 yp | Bekliyor | Bekliyor | Bekliyor |
| B2 | 8.394.754 | `layer4` ve `fc` dışındaki bloklar | B1 dahil 8–13 epoch | 0,7670 ± 0,0344 | %80,96 ± 3,79 yp | %71,90 ± 2,22 yp | Bekliyor | Bekliyor | Bekliyor |
| B3 | 11.177.538 | Yok | B1 dahil 15 epoch | **0,8038 ± 0,0048** | **%84,31 ± 0,08 yp** | **%75,22 ± 4,80 yp** | Bekliyor | Bekliyor | Bekliyor |

Ortalama ± örnek standart sapması üç seed üzerinden hesaplandı. yp yüzde puandır. Çoğunluk sınıfı deterministik kural olarak tek sonuçla verildi. Çoğunluk metrikleri eğitimde seçilen benign sınıfı ve doğrulama sınıf sayılarından hesaplandı. Lojistik regresyon fit süresi özellik çıkarmayı ve C aramasını kapsamaz. B3 işaretleri, şu an ölçülmüş yöntemlerdeki doğrulama liderlerini gösteriyor. [Model B deney kaydı](https://github.com/yusa447/ThyroidAI/blob/model-b/docs/model-b/DENEY_GUNLUGU.md)

### Baseline doğrulama karışıklığı

| Yöntem | Doğru benign | Yanlış malign | Kaçırılan malign | Yakalanan malign |
| --- | ---: | ---: | ---: | ---: |
| Çoğunluk | 1.405 | 0 | 503 | 0 |
| Lojistik regresyon | 952 | 453 | 204 | 299 |

## Sunumda kullanılacak yorum

> Çoğunluk sınıfı her görüntüye benign dediği için yüzde 73,64 doğruluk aldı ve 503 malign görüntünün hiçbirini yakalayamadı. Lojistik regresyon 299 malign görüntüyü yakaladı. Doğruluk yüzde 65,57’ye düşerken Macro-F1, 0,4241’den 0,6100’a çıktı. Bu sonuç, sınıf dengesizliği olan veri setimizde Macro-F1 ve malign duyarlılığını neden doğrulukla birlikte raporladığımızı gösteriyor.

Lojistik avantajı **0,1859 Macro-F1** ve **59,44 yüzde puan malign duyarlılığı**. Doğruluk farkı −8,07 yüzde puan. Lojistik regresyonun doğrulama malign precision’ı %39,76, özgüllüğü %67,76 ve ROC-AUC değeri 0,6879. Model A tamamlandıktan sonra ortak resmî test sonuçları ve hata analizi aynı final değerlendirme aşamasında eklenecek.
