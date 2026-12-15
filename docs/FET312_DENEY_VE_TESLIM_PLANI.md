# ThyroidAI FET312 deney ve teslim planı

15 Aralık 2026 · Uygulama planı. Sayımların kaynağı ve pilot öncesi kontrol listesi aşağıdadır.

**Araştırma sorusu.** Aynı ThyroidXL bölümlerinde ImageNet ön eğitimli ResNet-18'in B1, B2 ve B3 uyarlamaları, malignite sınıflandırmasında sıfırdan CNN'e ve basit baseline'a göre görüntü düzeyinde Macro-F1'i ne kadar değiştiriyor?

## 1. Ortak veri

| Bölüm | Görüntü | Hasta | Benign görüntü | Malign görüntü | Kullanım |
| --- | ---: | ---: | ---: | ---: | --- |
| Geliştirme için resmî train | 9541 | 3354 | 7052 | 2489 | Ortak train ve validation kaynağı |
| Ortak train, beklenen | 7633 | 2684 | 5647 | 1986 | Baseline, A ve B1/B2/B3 eğitimleri |
| Ortak validation, beklenen | 1908 | 670 | 1405 | 503 | Ayar, checkpoint ve B senaryosu seçimi |
| Resmî test | 2094 | 739 | 1120 | 974 | Kilit sonrası tek final değerlendirme aşaması |

Resmî kaynak 11.635 görüntü ve 4.093 hasta bildiriyor. Resmî GitHub tablosundaki hasta sayısı benign/malign sırasıyla resmî train için 2.477/877, resmî test için 386/353. Tablodaki görüntü adetleri deponun önceki COCO anotasyon sayımından, iç ayrım sayıları mevcut yöntemle beklenen değerlerden gelir. Hugging Face README'sindeki toplam ve bazı hasta adetleri resmî GitHub tablosuyla çelişiyor. Raporun kesin sayıları sabitlenmiş veri revizyonundaki yerel denetimden alınacak.

**Yeterlilik kararı.** İkili ders deneyi için adetler yeterli görünüyor. Azınlık sınıfında beklenen 503 validation görüntüsü (175 hasta) ve resmî testte 974 görüntü (353 hasta), yönergedeki yaklaşık 30 örnek kılavuzunu aşıyor. Ek ThyroidXL dışı hedef veri planlanmıyor. Verinin tek merkez ve cihazdan gelmesi, train/test sınıf oranlarının farklı olması ve aynı hastanın birden fazla görüntüsü bulunması genellenebilirliği sınırlar.

- `main` ortak 40 karakterli HF revizyonunu, anotasyon ve manifest SHA-256 değerlerini kaydeder. Her yetkili üye [veri kullanım kuralları](DATA_GOVERNANCE.md) uyarınca aynı revizyona erişir. Ekip içinde sürüm, hash ve toplu sayım paylaşılır.
- COCO `image_id → category_id → kategori adı` ile gerçek B-mode görüntüsüne etiket bağlanır. Açık hasta kimliğini gruplamada kullan. `Random(42)` ile benign ve malign hasta listelerini ayrı ayrı, önce sayısal sıralayıp karıştır. Her sınıfta ilk `round(n × 0.20)` hastayı validation'a, kalanı train'e ver. Resmî test bölmesini koru. Eğitim tohumları bu ayrımı değiştirmez.
- Ortak veri denetimi indirilen dosyaların varlığını ve okunabilirliğini, sınıf/hasta sayılarını, hasta/dosya adı kesişimlerini, birebir hash ve benzer görüntü çakışmalarını, etiket tutarlılığını, görüntü üstü işaretleri ve olası etiket sızıntısını kapsar. Test tarafının bütünlük kontrolü yalnız ayrım güvenliği içindir ve model skoru üretmez. Çakışmada resmî testi koru, geliştirme tarafındaki çakışmayı gider, yeni manifesti tüm modellere duyur. Başlangıçtaki katı beklenen sayımları düzeltmek gerekirse değişikliği gerekçelendir.
- Maskeler, bbox, TI-RADS, yaş, cinsiyet, hasta kimliği ve dosya adı modele girdi olarak verilmez. Sınıf uzayı iki patoloji etiketinden oluşur. Görüntülerden ayrıca belirsiz bir etiket türetilmez.

[ThyroidXL resmî depo](https://github.com/VNPT-AI-Official/ThyroidXL), [Hugging Face veri kartı](https://huggingface.co/datasets/VNPT-AI/ThyroidXL/blob/main/README.md), [MICCAI 2025 makalesi](https://doi.org/10.1007/978-3-032-05182-0_60), [ilk repo protokolü](EXPERIMENT_PROTOCOL.md).

## 2. Ortak eğitim ve değerlendirme

| Konu | Başlangıç ayarı |
| --- | --- |
| Girdi | Aynı B-mode kare, RGB, en-boy oranını koruyan 224×224 letterbox. A/B için sabit ImageNet mean (0.485, 0.456, 0.406) ve std (0.229, 0.224, 0.225). Baseline için aynı kareden aşağı örneklenmiş gri ton öznitelikleri. |
| Veri artırma | A ve B'nin train girdilerinde yatay çevirme p=0.5, ±7° dönüş, en çok %3 öteleme, parlaklık/kontrast 0.08. Validation/test deterministik. Lojistik regresyonda artırma kapalı ve raporda belirtilir. |
| A/B eğitimi | Batch 16, CUDA AMP, AdamW, weight decay 1e-4, scheduler yok. Train görüntü sayısından ağırlıklı cross entropy, `w_c=n/(2*n_c)`. Bellek gerekirse A ve B için ortak batch 8 ile tekrar pilot yap. |
| Bütçe | A en çok 15 epoch, B2/B3 için B1 dahil en çok 15 epoch. B1 başlık senaryosunun 3 epoch maliyeti ayrı görünür. Yaklaşık 30 dk/Colab koşusu hedefi. A ve B3'ü 1–2 epoch ölçüp B1 süresi, veri okuma ve validasyonu da tahmine kat. RTX 3050 ölçümünü Colab ölçümünden ayrı kaydet. Gerekirse ortak epoch veya train alt kümesi pilotla belirlenir. Validation ve test aynı kalır. |
| Seçim | A, B2 ve B3 için erken durdurma patience=4, min_delta=0.001. Checkpoint önce en yüksek görüntü val Macro-F1, eşitlikte düşük val loss, yine eşitlikte erken epoch. |
| Tohumlar | Ayar denemeleri 42. Son yapılandırmalar 42, 123, 2026. B senaryosu üç tohumun ortalama val Macro-F1'ına göre seçilir. Eşitlikte ortalama val loss, ardından daha az eğitilebilir parametre. |
| Metrik ve çıkarım | Ana metrik görüntü Macro-F1 (0 ve 1 sınıflarının F1 değerlerine eşit ağırlık). Ortak test metrikleri Macro-F1, accuracy, malign recall. Ek olarak malign precision, specificity, balanced accuracy, AUROC ve karışıklık matrisi. İki sınıf sırası 0/1, A/B argmax, lojistik regresyon varsayılan karar sınırı. PyTorch değerlendirmesi `model.eval()` ve `torch.no_grad()` ile. Ort. ± örnek SS, `ddof=1`. Hasta düzeyi ayrı ek tablo olarak olasılıkların ortalaması ve eşik 0.5 ile verilebilir. |

ResNet-18 için torchvision varsayılan geometrisi kısa kenar 256 ve merkezden 224 kırpmadır. Ortak letterbox, nodülün kenara yakın olduğu kareleri kırpmamak için kullanılan belgeli uyarlamadır. Giriş boyutu ve kanal normalizasyonu ön eğitim ağırlıklarıyla uyumludur. ImageNet-1K kaynak dokümanını ve ThyroidXL'in kaynak/kohort bilgisini inceleyip test örneği örtüşmesi kontrolünün dayanağını rapora ekle. Her iki arşiv üzerinde birebir karşılaştırma yapılırsa sonucu ayrıca kaydet. [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

## 3. Dal sorumlulukları ve uygulama sırası

| Dal | Görev | Teslim |
| --- | --- | --- |
| `main` | Veri revizyonu ve gerçek dosya denetimi, tek ortak manifest/loader ve metrik sözleşmesi. Ardından dalların entegrasyonu ve tek final değerlendirmesi. | Ortak README, requirements, split üretim talimatı ve hash, final değerlendirme, rapor ve paket |
| [`baseline`](https://github.com/yusa447/ThyroidAI/blob/baseline/docs/baseline/BILINMESI_GEREKENLER.md) | Train çoğunluk sınıfı ve lojistik regresyon. Validation'da üç C adayı. | Notebook 1, iki baseline'ın sonuçları, parametre ve süre |
| [`model-a`](https://github.com/yusa447/ThyroidAI/blob/model-a/docs/model-a/BILINMESI_GEREKENLER.md) | Özgün CNN, derinlik ve LR denemesi. Seçilen varyantı üç tohumla eğit. | Notebook 2, mimari tablosu, arama tablosu, öğrenme eğrileri |
| [`model-b`](https://github.com/yusa447/ThyroidAI/blob/model-b/docs/model-b/BILINMESI_GEREKENLER.md) | ResNet-18 B1/B2/B3. Her tohumda B2/B3'ü aynı B1 ağırlığından başlat. | Mevcut notebook 3, üç senaryonun doğrulaması, öğrenme eğrileri ve maliyet |

1. Ortak veri ve preprocessing kodu için `model-b` içindeki `data.py` ve `transforms.py` uygulamasını inceleyip ortak kısmı `main` altında paylaş. Tüm dallar aynı ortak kod ve manifest çıktısıyla çalışsın. B eğitimi modüle özgü kalır. Gerçek veri denetimi ve sentetik veriyle duman testi tamamlandıktan sonra ortak commit'i dallara aktar.
2. Model sahipleri train/validation pilotunu ve arama koşularını kaydeder. Her koşuda model/senaryo, kod SHA, veri revizyonu, manifest hash, seed, ayarlar, toplam/eğitilebilir parametre, dondurulan bloklar, seçilen ve gerçekleşen epoch, süre, cihaz ve metrikler bulunur. A ve her B senaryosunda epoch bazında train/val loss ile Macro-F1 kaydedilir. GPU bellek tepesini pilotta kaydet.
3. Ayarları ve seçilen checkpoint'leri testten önce kilitle. Resmî testte son checkpoint'lerin her biri için tek çıkarım yap. Hata analizini aynı çıkarımın yerel tahminlerinden üret. Ortak tabloda iki baseline, son A, B1, B2 ve B3 için eğitilebilir/toplam parametre, donan katmanlar, toplam epoch/süre, val Macro-F1 ve üç test metriği ver. B1'in süresini B2/B3'ün uçtan uca süresine dahil et. Metrik başına en iyi değeri işaretle.
4. En iyi A ve val ile seçilen B için karışıklık matrisi ve tipik hataları raporla. Gerçek ve tahmin edilen sınıfla birlikte tipik yanlışların ortak özelliğini anonim açıklamalar ve toplu sonuçlarla göster. Rapor/video için örnek görüntü gerekiyorsa yazılı izin kapsamında değerlendir. B'nin kazancı varsa büyüklüğünü, bütçesini ve aşırı öğrenme eğrilerini tartış. A ve B mimarileri de farklı olduğu için fark yalnızca ön eğitim etkisi olarak yorumlanamaz.

## 4. Teslim ve kaynak eşlemesi

- Son değerlendirme PDF'inin 1–6. bölümleri iki baseline, sıfırdan A, B1/B2/B3, ortak bölme, üç tohum, tek final test aşaması, ortak tablo ve hata analizini kapsar.
- ZIP içindeki PDF ve DOCX yönergenin 4–7. sayfaları veri hacmi ve Colab bütçesini, dosya adlarını, çalıştırılabilir notebook'u ve iki kanaldan teslimi açıklar. Proje önerisi şablonu amaç/veri/iş bölümünün kaydı. Final Word şablonu rapor yapısıdır. Modelleme PDF'ine göre şablonun B tablolarına B3 satırı eklenir.
- Word şablonundan 8–10 sayfa ana metinli PDF, IEEE veri/ağırlık/kod kaynakları, README, requirements.txt ve yeni Colab oturumunda çalışan notebook'lar. Videoda ekip üyeleri kendi katkısını anlatır. Video en çok 10 dk, YouTube açık/liste dışı ve MP4 depoda. PDF kapağında GitHub ve YouTube bağlantıları.
- Son dosya adlarında mevcut Notebook 3 ile aynı üye sırası ve `ThyroidAI_FET312` öneki. Son ekler `_1.ipynb`, `_2.ipynb`, `_3.ipynb`, `_ProjectReport.pdf`, `_Presentation.mp4`. Teslimler GitHub ve tek ALMS ZIP'inde. Her üye ALMS'ye ayrı yükler ve not ALMS dosyalarından verilir. Özel depoda hocanın erişimi teslimden önce düzenlenir.
- Gizlilik ve erişim koşulları [veri kullanım kurallarında](DATA_GOVERNANCE.md). Ham veri yerine yetkili edinme ve sonuçların yeniden üretim adımları sağlanır.
