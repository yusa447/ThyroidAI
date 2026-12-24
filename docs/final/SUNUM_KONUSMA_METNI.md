# ThyroidAI · 10 Dakikalık Sunum Konuşma Metni

Toplam hedef süre: **~9 dakika 20 saniye** (yönerge üst sınırı: **10:00**). Konuşma paylaşımı gerçek iş bölümüne göre düzenlenmiştir:

| Ekip Üyesi | Öğrenci No | Slaytlar | Hedef Süre | Anlatılan Bölüm |
| --- | --- | --- | ---: | --- |
| **Hamza Yazıcı** | 23040101120 | 1–2, 10–12 | ~3:10 | Kapak, Problem, Hata Analizi, Yanıt/Sınırlılıklar, Kaynakça |
| **Hogır Tasman** | 24040101013 | 3–6 | ~3:10 | Veri/Protokol, Baseline, Model A Mimarisi ve Eğrileri |
| **Yuşa Tekdemir** | 23040101033 | 7–9 | ~3:00 | Model B (B1/B2/B3), ImageNet Örtüşmeme, Resmî Test |

*(Kayıt sırasında doğal konuşma temposuyla toplam 9–10 dk aralığına oturur; 10:00’ı aşmamak için Slayt 6 ve 8’i kısa tutun.)*

---

## Slayt 01 — Kapak
**Konuşmacı:** Hamza Yazıcı · **Süre:** ~0:20 (`00:00 – 00:20`)

> Merhaba hocam. Biz ThyroidAI ekibi: Yuşa Tekdemir, Hogır Tasman ve ben Hamza Yazıcı. Derin Öğrenme dersi final projemizde, tiroid ultrason görüntülerinde aktarım öğrenmesinin sıfırdan eğitilen bir CNN ve basit temel modellere kıyasla performansını adil ve sızıntısız bir protokolle değerlendirdik. Çalışmamız yalnızca akademik model değerlendirmesidir; klinik tanı amacı taşımaz.

## Slayt 02 — Problem Tanımı ve Araştırma Sorusu
**Konuşmacı:** Hamza Yazıcı · **Süre:** ~0:40 (`00:20 – 01:00`)

> Çalıştığımız görev B-mode tiroid ultrason görüntülerinde ikili sınıflandırma: iyi huylu (benign, 0) ve kötü huylu (malignant, 1). Maske, TI-RADS veya hasta bilgisi gibi yardımcı veriler modele girmiyor; yalnızca ham görüntü kullanılıyor. Araştırma sorumuz şu: Aynı hasta bazlı ThyroidXL bölümlerinde ImageNet ön eğitimli ResNet-18'in B1, B2 ve B3 uyarlamaları, sıfırdan eğitilen özel CNN'e ve basit temel modellere göre görüntü düzeyinde Macro-F1'i ne kadar değiştirir? Geliştirme verisinde malign sınıfı yalnızca %26 olduğu için doğruluk yanıltıcı olabiliyor; bu yüzden ana metriğimiz Macro-F1, yanında doğruluk, malign duyarlılığı, özgüllük ve ROC-AUC raporluyoruz.

## Slayt 03 — Veri Seti ve Sızıntısız Ortak Protokol
**Konuşmacı:** Hogır Tasman · **Süre:** ~0:55 (`01:00 – 01:55`)

> Veri setimiz MICCAI 2025'te yayımlanan ThyroidXL. Sabitlediğimiz Hugging Face revizyonu ve tek ortak manifest SHA-256 ile üç dalın tamamı birebir aynı bölünmeyi kullandı. Resmî test kümesi olan 2.094 görüntü ve 739 hastayı en sonda bir kez açmak üzere kilitledik. Kalan 9.541 görüntüyü hasta kimliği bazında %80/%20 eğitim ve doğrulama olarak böldük. Aynı hastanın tüm görüntüleri tek bölmede tutuldu; bölümler arası hasta, dosya adı ve birebir SHA-256 çakışması sıfır olarak doğrulandı. Tüm derin modeller aynı 224×224 en-boy oranı korunmuş letterbox girdisini, eğitimde hafif veri artırmayı ve en fazla 15 epoch ile 3 tohumlu (42, 123, 2026) ortak bütçeyi kullandı.

## Slayt 04 — Temel Modeller (Baseline)
**Konuşmacı:** Hogır Tasman · **Süre:** ~0:45 (`01:55 – 02:40`)

> İlk olarak iki temel model kurduk. Çoğunluk sınıfı kuralı her görüntüye benign diyerek doğrulamada %73,64 doğruluk elde etti ama 503 malign görüntünün hiçbirini yakalayamadı; resmî testte ise Macro-F1 yalnızca 0,3485 oldu. İkinci olarak 32×32 gri tonlu piksel vektörleriyle ve yalnızca eğitimde fit edilen StandardScaler ile dengeli L-BFGS lojistik regresyon eğittik. Üç C adayı arasından doğrulama Macro-F1'e göre C=0,1 seçildi (0,6100 ± 0,0000). Bu basit model 1.025 parametreyle resmî testte 0,6689 Macro-F1 ve 0,7348 ROC-AUC üreterek ileride göreceğiniz üzere sıfırdan CNN'i bile zorlayan güçlü bir alt sınır oluşturdu.

## Slayt 05 — Model A: Özel Mimari ve Manuel Ayar Araması
**Konuşmacı:** Hogır Tasman · **Süre:** ~0:50 (`02:40 – 03:30`)

> Model A'yı PyTorch'ta sıfırdan ve rastgele ağırlıklarla tasarladık. Her blok 3×3 konvolüsyon, BatchNorm, ReLU ve MaxPool katmanlarından oluşuyor; sonunda global ortalama havuzlama, 0,3 Dropout ve 2 sınıflı doğrusal başlık var. Seed 42'de üç adımlı manuel ayar araması yaptık. Üç bloklu A1 0,5828 Macro-F1'de kaldı; dördüncü bloğu eklediğimiz A2 0,6186 ile en iyi sonucu verdi. Öğrenme hızını 3e-4'e düşürdüğümüz A3 ise 0,6028 aldı. Seçilen 4 bloklu, 389.410 parametreli A2 yapılandırmasını üç tohumla eğittiğimizde doğrulama Macro-F1 ortalamamız 0,6311 ± 0,0142 oldu.

## Slayt 06 — Model A Öğrenme Eğrileri (3 Tohum)
**Konuşmacı:** Hogır Tasman · **Süre:** ~0:40 (`03:30 – 04:10`)

> Model A'nın üç tohumdaki eğitim ve doğrulama eğrilerine baktığımızda, eğitim kaybı düzenli düşerken doğrulama kaybında ve Macro-F1'de epoch'lar arasında belirgin dalgalanmalar görüyoruz. Sınıf ağırlıklı çapraz entropi altında model eşiği bazen neredeyse tüm örnekleri malign veya benign tahmin edecek şekilde salınıyor. Erken durdurma 8–9. epoch'larda devreye girdi ve en iyi doğrulama ağırlıklarını 4. ve 5. epoch'larda yakaladık. Bu tablo, sıfırdan eğitilen küçük bir CNN'in 15 epoch bütçede kararlı bir temsile oturmakta zorlandığını gösteriyor. Şimdi Model B ve final test sonuçları için sözü Yuşa'ya bırakıyorum.

## Slayt 07 — Model B (ResNet-18) ve Ön Eğitim Örtüşmeme Kontrolü
**Konuşmacı:** Yuşa Tekdemir · **Süre:** ~1:00 (`04:10 – 05:10`)

> Teşekkürler Hogır. Model B için torchvision IMAGENET1K_V1 ağırlıklı ResNet-18 kullandık ve ağın ne kadarının uyarlanmasının etkisini görmek için üç senaryo çalıştırdık. B1'de tüm omurgayı dondurup yalnız yeni başlığı 3 epoch eğittik; 1.026 eğitilebilir parametreyle doğrulamada 0,6142 aldık. Ardından B2 ve B3'ü rastgele gradyanlardan korumak için her tohumda aynı B1 checkpoint'inden başlattık. B2'de layer4 ve başlık çözüldü, doğrulama Macro-F1 0,7670'e sıçradı. B3'te ise tüm ağı küçük öğrenme oranlarıyla (1e-4 / 1e-5) açtık ve 0,8038 ± 0,0048 ile en yüksek ve en kararlı doğrulama skorunu elde ettik. Ayrıca hocamızın istediği ön eğitim örtüşmeme kontrolünü üç köken kanıtıyla belgeledik: ImageNet-1K 2012 yılına ait, doğal nesne fotoğrafları içeren açık bir veri setiyken ThyroidXL MICCAI 2025'te yayımlanan izinli ve tek merkezli klinik ultrason veri setidir. ImageNet'in 1,28 milyon ham görüntüsü yerel ortama indirilip piksel/hash taraması yapılmamıştır; ancak bu üç yapısal ayrım örtüşme olasılığını pratik olarak dışlamaktadır.

## Slayt 08 — Model B Öğrenme Eğrileri (Seed 42: B1 → B2 → B3)
**Konuşmacı:** Yuşa Tekdemir · **Süre:** ~0:50 (`05:10 – 06:00`)

> Seed 42 eğitim eğrilerimiz ince ayarın dinamiklerini çok net gösteriyor. B1 üç epoch'ta 0,6415'e kadar çıkıp doygunluğa ulaştı. B2'de eğitim skoru hızla yükselirken doğrulama performansı 6. epoch'ta 0,7965 zirvesini gördükten sonra dalgalanarak geriledi; yani aşırı öğrenme başladı ve en iyi checkpoint'i doğrulamayla kurtardık. B3 ise tüm katmanlar küçük öğrenme oranıyla güncellendiği için 11. epoch'a kadar dengeli biçimde iyileşip 0,8033'e ulaştı. Aynı örüntü seed 123 ve 2026'da da tekrarlandı ve B3'ün üç tohum arası standart sapması yalnızca 0,0048 oldu.

## Slayt 09 — Birleşik Karşılaştırma Tablosu (Resmî Test)
**Konuşmacı:** Yuşa Tekdemir · **Süre:** ~1:10 (`06:00 – 07:10`)

> Ayarları kilitledikten sonra 2.094 görüntü ve 739 hastadan oluşan resmî test kümesini tek seferde çalıştırdık. Çoğunluk sınıfı 0,3485 Macro-F1 aldı. İlginç ve dürüst bir bulgu olarak, güçlü L2 düzenlileştirmeli lojistik regresyon 0,6689 Macro-F1 ile hem Model A'nın (0,6374 ± 0,0503) hem de yalnız başlığı eğitilen B1'in (0,6572 ± 0,0101) hafifçe önünde yer aldı. Omurga çözüldükçe tablo kökten değişti: B2 0,7701 Macro-F1'e çıktı, B3 ise 0,8136 ± 0,0123 Macro-F1, %81,61 doğruluk, %75,50 malign duyarlılığı ve 0,9039 ROC-AUC ile tüm ölçütlerde açık ara lider oldu. Doğrulamayla test arasında performans kaybı yaşanmadı. Ayrıca her hastanın görüntülerinin ortalama olasılığını alıp 0,5 eşiğiyle baktığımızda, 739 hastada B3 Macro-F1'i 0,8452'ye ve ROC-AUC'yi 0,9321'e yükseldi. Şimdi hata analizi ve kapanış için sözü Hamza'ya devrediyorum.

## Slayt 10 — Model A vs Model B3 · Anonim Hata Analizi
**Konuşmacı:** Hamza Yazıcı · **Süre:** ~0:55 (`07:10 – 08:05`)

> Teşekkürler Yuşa. Veri kullanım iznimiz gereği ham hasta görüntülerini yayımlamadık; hata analizini aynı test tahminleri üzerinden anonim ve toplu metriklerle gerçekleştirdik. Karışıklık matrislerinde her iki modelin de ağırlıklı olarak yanlış negatif yönünde hata yaptığını görüyoruz: Model A ortalama 481,7 malign görüntüyü kaçırırken B3 bunu 238,7'ye düşürerek yarıdan fazla azalttı. Eşleştirilmiş karşılaştırmada test görüntülerinin %56,2'sinde ikisi de doğru, %25,4'ünde yalnız A yanlış, %9,1'inde yalnız B3 yanlış ve %9,2'sinde (193,7 görüntü) ikisi de yanlış. Bu ortak hataların %70,4'ü zorlu malign görüntüler. Önemli bir kalibrasyon farkı da var: Model A olasılıkları 0,5 civarına sıkıştırdığı için neredeyse hiç yüksek güvenli hata yapmıyor; B3 ise çok daha keskin ayrım yapıyor ama yanıldığında 58 yüksek güvenli FP ve 89 yüksek güvenli FN üretiyor. Ayrıca çoklu görüntülü 707 hastada her iki model de yaklaşık %28 oranında aynı hastanın farklı kesitlerine çelişkili tahmin verdi; hasta düzeyi ortalamanın neden skor artırdığını da bu doğrudan açıklıyor.

## Slayt 11 — Araştırma Sorusunun Yanıtı ve Sınırlılıklar
**Konuşmacı:** Hamza Yazıcı · **Süre:** ~0:45 (`08:05 – 08:50`)

> Araştırma sorumuzun yanıtı nettir: Evet, aktarım öğrenmesi büyük katkı sağlamıştır — ancak yalnızca omurga ince ayarlandığında. B3, Model A'ya göre +0,1763, lojistik regresyona göre +0,1447 ve dondurulmuş B1'e göre +0,1565 Macro-F1 artışı sağladı. Dürüstçe belirtmemiz gereken dört sınırlılık var: birincisi, Model A (389 bin) ile ResNet-18 (11,18 milyon) mimari kapasite bakımından da farklıdır; bu yüzden fark yalnız ön eğitime indirgenemez, gelecekte sıfırdan ResNet-18 ablasyonu eklenebilir. İkincisi, veri tek merkezlidir ve malign oranı eğitimde %26 iken resmî testte %46,5'tir; bu ön olasılık kayması eşikleri ve FN oranını etkilemektedir. Üçüncüsü, eğitimler farklı dizüstü GPU'larda yürütüldü ancak ortak 15 epoch bütçesi korundu. Dördüncüsü, bu çalışma akademik bir prototiptir ve gelecek sürümde yakın kopya ile ultrason işaret taraması da eklenebilir.

## Slayt 12 — Yeniden Üretilebilirlik, Teslim ve Kaynakça (IEEE)
**Konuşmacı:** Hamza Yazıcı · **Süre:** ~0:30 (`08:50 – 09:20`)

> Tüm kodlar, üç teslim not defterimiz, sabit veri revizyonu, manifest hash'i, ortam dosyası ve anonim sonuç raporları GitHub main dalımızda yer alıyor. Raporumuzda kullandığımız veri seti, ImageNet-1K, ResNet-18 ve kütüphaneler IEEE biçiminde atıflanmıştır. Hem GitHub depomuzu hem de bu sunum videosu bağlantısını rapor kapağına ekledik ve tüm teslimleri tek ZIP olarak ALMS'ye yükleyeceğiz. Bizi dinlediğiniz için teşekkür ederiz.

---

## Kayıt, Sıkıştırma ve Teslim Kontrol Listesi

1. **Sunum ekranı:** [ThyroidAI_FET312_Sunum.html](ThyroidAI_FET312_Sunum.html) dosyasını tarayıcıda açıp `F` ile tam ekran yapın (veya [ThyroidAI_FET312_Sunum.pptx](ThyroidAI_FET312_Sunum.pptx) kullanın). `N` tuşu konuşma notlarını açıp kapatır.
2. **Kayıt:** 1080p, 30 fps ekran kaydı (OBS Studio veya Zoom/Teams). İsteğe bağlı olarak konuşanın küçük kamera görüntüsü köşede olabilir. Her üye kendi bölümünü seslendirir.
3. **Gizlilik:** Kayıtta ham ultrason görüntüsü, hasta kimliği veya `.cache`/`data/raw` klasörünü göstermeyin.
4. **Dosya adı:** `YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_Presentation.mp4`
5. **GitHub 100 MB altına sıkıştırma (`ffmpeg`):**

```powershell
ffmpeg -i kayit_ham.mp4 -c:v libx264 -preset medium -crf 28 -vf "scale=1280:-2" -c:a aac -b:a 96k YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_Presentation.mp4
```

6. **YouTube + ALMS:** Videoyu YouTube’a **herkese açık** veya **liste dışı** yükleyin; bağlantısını final PDF raporun kapak sayfasına yazın. `<100 MB` `.mp4` dosyasını GitHub’a ve her 3 üyenin ayrı ayrı yükleyeceği ALMS ZIP’ine ekleyin.
