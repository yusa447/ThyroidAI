# Model B dalı · Bilinmesi gerekenler

Tüm dallar aynı ThyroidXL görüntülerini ve hasta bazlı ayrımı kullanır. Etiketler `benign=0` ve `malignant=1`. Ortak manifest, veri sürümü ve sayıların sahibi `main` dalıdır. Sınıf ağırlığı veya scaler yalnız eğitimden hesaplanır. Yapılandırma seçimi için yalnız doğrulama kullanılır. Resmî test, ekip ayarları kilitledikten sonra ortak final değerlendirmesinde açılır. Ham görüntü, anotasyon, hasta kimliği, hasta bazlı manifest ve checkpoint yerel kalır.

Ortak sayımlar, giriş standardı ve teslim biçimi için [FET312 deney ve teslim planı](https://github.com/yusa447/ThyroidAI/blob/main/docs/FET312_DENEY_VE_TESLIM_PLANI.md).

Model B aynı hedef görüntülerle eğitilir. B'ye özgü dış kaynak, başlangıç için kullanılan `torchvision.models.ResNet18_Weights.IMAGENET1K_V1` ağırlıklarıdır. Yeni başlık `Dropout(0.3) → Linear(512,2)`.

| Senaryo | Eğitilen blok | Başlık LR | Omurga LR | Epoch üst sınırı | Beklenen eğitilebilir / toplam |
| --- | --- | ---: | ---: | --- | ---: |
| B1 | Yalnız fc | 1e-3 | — | 3 | 1.026 / 11.177.538 |
| B2 | layer4 ve fc | 3e-4 | 1e-4 | B1 sonrası 12 | 8.394.754 / 11.177.538 |
| B3 | Tüm model | 1e-4 | 1e-5 | B1 sonrası 12 | 11.177.538 / 11.177.538 |

- Bu tablo mevcut `configs/experiment.yaml` ayarlarıyla eşleşir. Senaryolar önceden tanımlıdır, ek LR taraması planlanmadı. Her seed (42, 123, 2026) için B1'i ImageNet'ten başlat. Sonra B2 ve B3'ü aynı seed, batch ve manifest hash'ine ait **aynı** en iyi B1 checkpoint'inden bağımsız başlat. B2/B3 için yeni AdamW kur. Dondurulan modülleri BatchNorm dahil eval modunda tut. Parametre sayılarını gerçek modelden doğrula.
- Mevcut B1 pilotu iki epoch ve seed 42. B3'ün süresi ve CUDA tepe belleği için ayrıca kısa train/val bütçe ölçümü yap. B1 pilot checkpoint'i final B2/B3'e girdi olmaz. Mevcut `train_b` komutları ve notebook `README.md` altında tarif ediliyor. İlk adımda gerçek, yetkili arşivde data loader ve split hash'ini doğrula. Şu an kodda train/val dosya açma ve birebir hash kontrolü var. Ortak denetimde revizyon pinleme, yakın kopya ve resmî test sızıntısı kontrolleri tamamlanacak.
- Mevcut notebook train/val eğrilerini ve model maliyetini üretiyor. Her B senaryosu için üç seed'li ölçümleri raporla, en iyi B'yi ortalama val Macro-F1 ile seç. B2/B3'te B1 dahil toplam eğitim süresini ver. B1 ve ince ayar eğrilerinde aşama geçişini göster. Ortak final değerlendirici, tüm senaryoların dondurulmuş ayarlarını ve yerel checkpoint'lerini kullanır.
- Ön eğitim kaynağını ve normalizasyonu IEEE atfıyla belgeleyip ImageNet/ThyroidXL örtüşmesi için yapılan kontrolü raporla. Letterbox ortak geometridir, kaynak ağırlığın beklediği kanal normalizasyonu korunur.
