# Deney protokolü v0.1 (10 Aralık 2026)
## Problem
İkili görüntü sınıflandırma: benign/malign tiroid nodülü. Çıktı iki logit; argmax. Tıbbi teşhis değil, araştırma sınıflandırıcısı. Tek soru: aktarım öğrenmesinin sıfırdan CNN ve basit baseline'a katkısı. A ve B farklı mimariler olduğu için farkı yalnızca ön eğitime nedensel olarak atfetmeyin; zaman kalırsa ResNet18(weights=None) ek ablation, zorunlu değil.

## Veri
Gerçek COCO annotation dosyalarının sayımı: 9.541 train görüntüsü (7.052 benign, 2.489 malign; 3.354 hasta), 2.094 resmi test (1.120 benign, 974 malign; 739 hasta). 11.635 görüntü, 4.093 hasta. Hasta ve dosya adı kesişimi 0; her görüntüde tek annotation; hasta sınıfları tutarlı. HF otomatik viewer satır sayısı klinik görüntü adedi değildir. Ham dosyaların varlığı/bozukluğu/mükerrerliği henüz kontrol edilmedi.
Train hastalarını sınıfa göre sıralayıp Python Random(42) ile her sınıf listesini sırayla shuffle et, round(n*0.20) ilk hastayı val yap. Test resmi olarak korunur. Beklenen train: 2684 hasta, 7633 görüntü (5647/1986); val: 670 hasta, 1908 (1405/503). Sınıf sırası 0,1; hasta ID tam sayı, sıralı. Arşiv revizyonu ve bu sayımlar değişirse fail closed ve raporla. Yerel split manifesti ve SHA256 üret; hasta ID/etiket manifestini repo/ALMS'ye yükleme. Üç model aynı split ve girdiyi kullanır.

## Ön işleme
Yalnız RGB dönüştürülmüş B-mode gerçek PNG görüntülerini kullan. COCO kategorisi image_id ile eşleşir; HF viewer images/masks klasör etiketini hastalık etiketi sanma. Mask, bbox, TI-RADS, yaş, cinsiyet, dosya adı ve metadata girdi değildir. En-boy oranını koru, 224x224 letterbox, sabit ImageNet mean/std her iki CNN için; bu dış kaynaktan sabit olup hedef testten hesaplanmaz. Train'de hafif augmentation, val/test deterministik. Baseline aynı letterbox girdisinden 32x32 gri ton vektörü ve train-only standardizasyon; çoğunluk tahminini de raporla. Görüntü işaretleri/overlay, duplicate SHA256 ve perceptual benzerlik, split kesişimi, boyut, bozuk dosya, metadata etiket/tanımlayıcı sızıntısı denetimi yapılır. Çakışma çıkarsa resmi test korunur; geliştirme tarafındaki çakışan kayıtlar çıkarılır, yeniden manifest ve gerekçe oluşturulur, bütün modeller ortak yeni manifesti kullanır.

## Model A
4 konvolüsyon bloğu (32,64,128,256), Conv3x3 padding=1 + BatchNorm + ReLU + MaxPool2d; AdaptiveAvgPool(1), dropout=.3, Linear(256,2). Rastgele başlangıç, pretrained yok. Model parametre sayısını koddan hesapla.

## Model B
torchvision ResNet18, IMAGENET1K_V1; fc yerine Dropout(.3)+Linear(512,2). Modelleme ölçütleri için üç senaryo:

| Senaryo | Eğitilen katmanlar | Başlık LR | Omurga LR | Epoch sınırı |
|---|---|---:|---:|---:|
| B1 | fc | 1e-3 | — | 3 |
| B2 | layer4 ve fc | 3e-4 | 1e-4 | B1 sonrası 12 |
| B3 | Tüm ağ | 1e-4 | 1e-5 | B1 sonrası 12 |

B2 ve B3 aynı seed'deki B1'in en yüksek doğrulama Macro-F1 checkpoint'inden bağımsız başlar. Donmuş bloklar BatchNorm dahil değerlendirme modundadır. Bütçeyi B2/B3 için B1 dahil 15 epoch, B1 için başlık eğitimindeki 3 epoch olarak raporla. Pilot B1 iki epoch ve seed 42 ile ölçülür. Pilot ağırlıkları B2/B3 başlangıcı olarak kullanılmaz.

## Deney
Batch 16, CUDA AMP, AdamW, weight decay 1e-4, train-only inverse-frequency CE: n/(2*n_c). Pilot bellek sınırına takılırsa batch 8'i ölç ve karşılaştırılacak CNN koşuları için ortak boyutu kaydet. A için LR [1e-3,3e-4]; baseline C [0.1,1,10]. B senaryoları tabloda önceden tanımlanmıştır; olası ek ayar denemelerini doğrulamada yap ve bütçeye dahil et. Erken durdurma B2/B3 için patience 4, min_delta .001. En iyi checkpoint en yüksek val Macro-F1, eşitlikte düşük val loss, sonra erken epoch. Nihai A ve B1/B2/B3 her biri seed 42/123/2026 ile ayrı eğitim; aynı val ayrımı. Baseline deterministikse tek değer ve SS=0 açıklaması. Ana metrik görüntü Macro-F1; malign precision/recall, accuracy, balanced accuracy, specificity, ROC-AUC ve karışıklık matrisi ikincil. Ek hasta düzeyi: ortalama malign olasılığı, >=.5 malign. Model.eval() ve no_grad(). Test tüm ayarlar dondurulduktan sonra tek aşamada (her final checkpoint için bir çıkarım). Öğrenme eğrileri A ve her B senaryosu için ayrı raporlanır. Sonuç tablosu baseline, A, B1, B2, B3; her satırda eğitilebilir parametre, dondurulan katman, epoch veya süre, doğrulama skoru ve en az iki test metriği, ortalama ± örnek SS.

## Rapor ve teslim
8–10 sayfa (kapak, kaynakça ve ekler hariç), Word şablonundan PDF; IEEE atıflar, problem/veri, baseline, A/B, ayar araması, parametre sayısı, süre, eğriler, sonuç tablosu (ortalama±SS), hata analizi, sınırlılıklar, yeniden üretim. En fazla 10 dk video YouTube public/unlisted ve mp4; GitHub ve ALMS ZIP, her ekip üyesi ayrı teslim. Veriyi/checkpoint'i repoya ya da teslim ZIP'ine koyma. Private depo kalırsa hocayı collaborator olarak ekle (teslim aşamasında yetkilendirme). Dosya adları öğrencilerin gerçek isim/numaralarıyla şablona göre. Şimdilik yalnız protokol, sonuçlar uydurulmayacak.
