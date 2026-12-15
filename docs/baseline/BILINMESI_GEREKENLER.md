# Baseline dalı · Bilinmesi gerekenler

Tüm dallar aynı ThyroidXL görüntülerini ve hasta bazlı ayrımı kullanır. Etiketler `benign=0` ve `malignant=1`. Ortak manifest, veri sürümü ve sayıların sahibi `main` dalıdır. Sınıf ağırlığı veya scaler yalnız eğitimden hesaplanır. Yapılandırma seçimi için yalnız doğrulama kullanılır. Resmî test, ekip ayarları kilitledikten sonra ortak final değerlendirmesinde açılır. Ham görüntü, anotasyon, hasta kimliği, hasta bazlı manifest ve checkpoint yerel kalır.

Ortak sayımlar, giriş standardı ve teslim biçimi için [FET312 deney ve teslim planı](https://github.com/yusa447/ThyroidAI/blob/main/docs/FET312_DENEY_VE_TESLIM_PLANI.md).

## Yapılacaklar

1. Önce train etiketlerinde kaç benign ve malign görüntü olduğunu say. En sık sınıfı sabitleyen çoğunluk baseline'ını kur. Mevcut sayımda bu sınıf benign. Her split'te etiketi tekrar hesaplama. Eğitim parametresi 0, kullanılan sınıf önselini kaydet.
2. Aynı 224×224 letterbox görüntüyü normalizasyondan önce gri tona çevir ve 32×32'ye indir. 1024 pikseli tek vektör yap. `StandardScaler` ve `LogisticRegression` adımlarını tek scikit-learn pipeline'ında yalnız train üzerinde fit et. Validation'a yalnız transform/predict uygula. `solver="lbfgs"`, L2, `class_weight="balanced"` ve `max_iter=1000` kullan. `C=[0.1, 1.0, 10.0]` değerlerini ayrı ayrı dene. Her adayda train verisi aynı ve görüntü artırma kapalı. Referans parametre çıktısı `coef_.size + intercept_.size` (beklenen 1025), scaler istatistikleri ayrı.
3. Üç C adayını seed 42 ile validation Macro-F1 üzerinden kıyasla. Eşitlikte daha küçük C. Yakınsama uyarısını, `n_iter_` değerini ve süreyi kaydet. Son C ile üç raporlama tohumunu kullan (42, 123, 2026), deterministik çözüm aynı değerleri veriyorsa sıfır SS'yi açıkla. Çoğunluk çıktısı da deterministiktir.
4. Her iki baseline için makro-F1, accuracy ve malign recall hesapla. Precision ve specificity de ortak değerlendiriciye verilebilir. Lojistik regresyon malign olasılığı `classes_` ile doğrulanan sınıf 1 sütunu. Çoğunluk için ROC-AUC gerekiyorsa sabit sınıf skoru verilmesini tabloda belirt.

## Teslim

`notebooks/` altında ekip sırası ve öneki Model B notebook'u ile aynı, `_1.ipynb` son ekli çalıştırılabilir notebook. Veri hazırlama, iki yöntem, üç C adayı, seçilen ayar, val metrikleri, ölçülen süre ve final değerlendirmede yeniden kullanılabilecek fit/predict giriş noktası. Ortak split hash'i tabloya ekle. Test tahmini final entegrasyonda ortak çalıştırılır.
