# Model A dalı · Bilinmesi gerekenler

Tüm dallar aynı ThyroidXL görüntülerini ve hasta bazlı ayrımı kullanır. Etiketler `benign=0` ve `malignant=1`. Ortak manifest, veri sürümü ve sayıların sahibi `main` dalıdır. Sınıf ağırlığı veya scaler yalnız eğitimden hesaplanır. Yapılandırma seçimi için yalnız doğrulama kullanılır. Resmî test, ekip ayarları kilitledikten sonra ortak final değerlendirmesinde açılır. Ham görüntü, anotasyon, hasta kimliği, hasta bazlı manifest ve checkpoint yerel kalır.

Ortak sayımlar, giriş standardı ve teslim biçimi için [FET312 deney ve teslim planı](https://github.com/yusa447/ThyroidAI/blob/main/docs/FET312_DENEY_VE_TESLIM_PLANI.md).

## Mimari ve ayar araması

Model A rastgele başlangıçlı özel PyTorch CNN. Ortak RGB görüntü `3×224×224`; her blok `Conv2d(3×3, padding=1, bias=False) → BatchNorm2d → ReLU → MaxPool2d(2)`. Giriş kanalından sonraki kanal dizisi `[32, 64, 128]` veya `[32, 64, 128, 256]`. Ardından `AdaptiveAvgPool2d(1) → Flatten → Dropout(0.3) → Linear(C, 2)`. Ağırlıkları PyTorch'un rastgele başlangıcıyla kur. Çıktı iki logit. Ağırlıklı CE kullanırken önceden softmax uygulama.

| Deneme | Bloklar | LR | Amaç |
| --- | --- | ---: | --- |
| A1 | 32 → 64 → 128 | 1e-3 | Küçük başlangıç |
| A2 | 32 → 64 → 128 → 256 | 1e-3 | Aynı hiperparametrelerle bir blok eklemenin etkisi |
| A3 | A1/A2 arasından validation ile seçilen derinlik | 3e-4 | Daha küçük LR'nin etkisi |

Manuel arama, üç koşu × seed 42. En iyi ayarı görüntü val Macro-F1 ile seç. Eşitlikte val loss, ardından daha küçük model ve aynı derinlikte ilk deneme. Seçilen ayarı 42, 123 ve 2026 ile ayrı final eğitimlerde çalıştır. Batch 16, AdamW, weight decay 1e-4, CUDA AMP, en çok 15 epoch, patience=4 ve min_delta=0.001. Ortak batch değiştirilirse seçim koşularını aynı batch ile karşılaştır. Her blok çıkış şekli ve eğitilebilir parametre sayısını koddan çıkar. Bu katmanlarla teorik sayı üç blokta 93.730, dört blokta 389.410. Ölçülen model özeti raporda esas alınır.

## Teslim

`notebooks/` altında ekip öneki ve `_2.ipynb` son eki; yeniden kullanılabilir model/eğitim modülü, arama tablosu, üç final koşu kaydı, her epoch train/val loss ve Macro-F1 grafiği. Pipeline'da `model.eval()` ve `torch.no_grad()` ile doğrula. Sınıf ağırlığını yalnız train'den oluştur. Veriler doğrulama için dönüştürülürken rastgele artırma uygulama. Pilot süresi, tepe CUDA belleği, seçilen epoch, toplam süre ve split hash'ini kaydet. Finalde yerel tahminlerden ortak hata analizine katkı ver.
