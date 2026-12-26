# ThyroidAI · Resmî Test Sonuçları, Hata Analizi ve Ön Eğitim Örtüşmeme Kontrolü

24 Aralık 2026 · Dal: `main` · Tek seferlik kilitli resmî test değerlendirmesi

- **Veri seti:** ThyroidXL (`VNPT-AI/ThyroidXL`) · sabit revizyon: `b15fe293bd74f1a8a4f05bf88bcdf06a1934125f`
- **Ortak geliştirme manifest SHA-256:** `21847fd926745861ea0e2b7c2124f95824137087ba8b59283bfc6059753a4456`
- **Resmî test anotasyon SHA-256:** `6fef1cd5d49657ea77cfca9eb86fcbe70d1d929c1c351966e32e3419591835aa`
- **Resmî test dağılımı:** **2.094** görüntü / **739** hasta (`1.120` benign görüntü / `386` hasta; `974` malign görüntü / `353` hasta). Testte `707` hastanın ≥2 görüntüsü vardır (hasta başına min 1, maks 8, ortalama 2,83 görüntü).
- **Gizlilik:** Ham görüntüler, anotasyon JSON dosyaları, hasta kimlikleri ve örnek bazlı tahmin CSV'leri yerelde tutulur ve yayımlanmaz; web demosu için yalnızca izinli **tohum 42 eğitilmiş model ağırlıkları** (ham veri içermeksizin) GitHub Release (`v1.0-weights`) üzerinden akademik kullanım ve atıfla paylaşılmaktadır ([DATA_GOVERNANCE.md](DATA_GOVERNANCE.md)).

---

## 1. Birleşik Karşılaştırma Tablosu (Görüntü Düzeyi, n=3 Tohum)

Ortalama ± örnek standart sapması (`ddof=1`) `42`, `123` ve `2026` tohumları üzerinden hesaplanmıştır. `yp` yüzde puandır. Çoğunluk sınıfı kural tabanlı tek ölçümdür; lojistik regresyon [6] L-BFGS altında deterministik olduğu için üç doğrulama tohumunda da birebir aynı sonucu vermiştir (SS = 0,0000) ve bu nedenle resmî test kümesinde `seed 42` modeli bir kez (`n=1`) değerlendirilmiştir. **Her ölçütte en iyi ortalama değer kalın işaretlenmiştir.**

| Model / Senaryo | Eğitilebilir / Toplam Param. | Dondurulan Katmanlar | Seçilen / Toplam Epoch (Süre) | Val Macro-F1 (ort. ± SS) | Test Macro-F1 (ort. ± SS) | Test Doğruluk (ort. ± SS) | Test Dengeli Doğruluk | Test Malign Precision | Test Malign Recall (ort. ± SS) | Test Özgüllük | Test ROC-AUC |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Çoğunluk sınıfı | 0 / 0 | Uygulanmaz | Eğitim etiketi sayımı (~0,00 sn, CPU) | 0,4241 | 0,3485 | %53,49 | %50,00 | %0,00 | %0,00 | %100,00* | 0,5000 |
| Lojistik regresyon (`C=0,1`) | 1.025 / 1.025 | Uygulanmaz | 319 iter. (2,08 ± 0,21 sn fit, CPU)** | 0,6100 ± 0,0000 | 0,6689 | %67,14 | %66,86 | %65,25 | %62,83 | %70,89 | 0,7348 |
| Model A (`4 blok CNN`, `lr=1e-3`) | 389.410 / 389.410 | Yok | 4/8, 4/8, 5/9 (~894,0 ± 622,0 sn aktif†) | 0,6311 ± 0,0142 | 0,6374 ± 0,0503 | %65,36 ± 3,33 yp | %64,40 ± 4,07 yp | %67,03 ± 1,22 yp | %50,55 ± 14,84 yp | %78,24 ± 6,84 yp | 0,7048 ± 0,0243 |
| Model B1 (`fc`) | 1.026 / 11.177.538 | ResNet-18 omurgası (`fc` hariç) | 3/3, 3/3, 3/3 (248,7 ± 36,6 sn) | 0,6142 ± 0,0245 | 0,6572 ± 0,0101 | %65,97 ± 1,15 yp | %66,05 ± 0,49 yp | %62,91 ± 3,59 yp | %67,32 ± 9,19 yp | %64,79 ± 10,12 yp | 0,7203 ± 0,0019 |
| Model B2 (`layer4 + fc`) | 8.394.754 / 11.177.538 | `layer4` ve `fc` dışı tüm bloklar | 3+6/10, 3+1/5, 3+4/8 (867,9 ± 78,8 sn‡) | 0,7670 ± 0,0344 | 0,7701 ± 0,0218 | %77,22 ± 2,28 yp | %76,94 ± 2,10 yp | %77,11 ± 4,18 yp | %72,86 ± 0,58 yp | %81,01 ± 4,66 yp | 0,8571 ± 0,0217 |
| **Model B3 (tüm ağ)** | 11.177.538 / 11.177.538 | Yok | 3+11/12, 3+11/12, 3+10/12 (1.367,9 ± 483,4 sn‡) | **0,8038 ± 0,0048** | **0,8136 ± 0,0123** | **%81,61 ± 1,13 yp** | **%81,22 ± 1,28 yp** | **%83,41 ± 0,37 yp** | **%75,50 ± 3,44 yp** | %86,93 ± 0,91 yp | **0,9039 ± 0,0056** |

*\*Çoğunluk sınıfı her görüntüye benign (0) dediği için özgüllüğü kural gereği %100,00’dür; anlamlı sınıflandırıcılar içinde en yüksek özgüllük **B3 (%86,93 ± 0,91 yp)** modeline aittir.*
*\*\*Lojistik regresyon fit süresi öznitelik çıkarmayı (`91,09 sn`) ve `C` aramasını içermez.*
*†Model A **RTX 4060 Laptop GPU** üzerinde eğitildi. Seed 123 epoch 6’da bilgisayar uyku moduna girdiği için ham duvar saati `13.711,97 sn` kaydedilmiştir (ham 3 seed ortalaması `5.442,36 ± 7.585,51 sn`); diğer 7 epoch’un ortalamasıyla hesaplanan tahmini aktif eğitim süresi `~894,0 ± 622,0 sn`’dir.*
*‡Model B1/B2/B3 **RTX 3050 Laptop GPU** üzerinde eğitildi. B2 ve B3 uçtan uca sürelerine ortak B1 (3 epoch) eğitim süresi dahildir.*

![Resmî Test Karşılaştırması](figures/ThyroidAI_Final_Test_Karsilastirmasi.svg)

### Tohum Bazında Resmî Test Değerleri (Model A ve Model B Senaryoları)

| Senaryo | Seed | Test Macro-F1 | Test Doğruluk | Test Malign Recall | Test Özgüllük | Test ROC-AUC | Karışıklık `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Model A | 42 | 0,5854 | %62,18 | %35,01 | %85,80 | 0,6792 | `[[961, 159], [633, 341]]` |
| Model A | 123 | 0,6858 | %68,82 | %64,58 | %72,50 | 0,7275 | `[[812, 308], [345, 629]]` |
| Model A | 2026 | 0,6409 | %65,09 | %52,05 | %76,43 | 0,7077 | `[[856, 264], [467, 507]]` |
| B1 | 42 | 0,6641 | %66,95 | %58,32 | %74,46 | 0,7224 | `[[834, 286], [406, 568]]` |
| B1 | 123 | 0,6618 | %66,24 | %66,94 | %65,62 | 0,7189 | `[[735, 385], [322, 652]]` |
| B1 | 2026 | 0,6455 | %64,71 | %76,69 | %54,29 | 0,7195 | `[[608, 512], [227, 747]]` |
| B2 | 42 | 0,7908 | %79,37 | %72,69 | %85,18 | 0,8754 | `[[954, 166], [266, 708]]` |
| B2 | 123 | 0,7473 | %74,83 | %73,51 | %75,98 | 0,8332 | `[[851, 269], [258, 716]]` |
| B2 | 2026 | 0,7723 | %77,46 | %72,38 | %81,88 | 0,8626 | `[[917, 203], [269, 705]]` |
| B3 | 42 | 0,8083 | %81,14 | %73,72 | %87,59 | 0,9038 | `[[981, 139], [256, 718]]` |
| B3 | 123 | 0,8276 | %82,90 | %79,47 | %85,89 | 0,9096 | `[[962, 158], [200, 774]]` |
| B3 | 2026 | 0,8049 | %80,80 | %73,31 | %87,32 | 0,8983 | `[[978, 142], [260, 714]]` |

---

## 2. Ek Hasta Düzeyi Toplulaştırma Tablosu (`n = 739` Hasta, `mean_probability ≥ 0,5`)

Protokoldeki ikincil raporlama kapsamında her hastanın tüm görüntülerine ait malign olasılıklarının ortalaması alınmış ve `≥ 0,5` eşiğiyle hasta düzeyi sınıflandırma değerlendirilmiştir (`386` benign, `353` malign hasta).

| Model / Senaryo | Hasta Macro-F1 (ort. ± SS) | Hasta Doğruluk | Hasta Dengeli Doğruluk | Hasta Malign Precision | Hasta Malign Recall | Hasta Özgüllük | Hasta ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Çoğunluk sınıfı | 0,3431 | %52,23 | %50,00 | %0,00 | %0,00 | %100,00* | 0,5000 |
| Lojistik regresyon (`C=0,1`) | 0,7021 | %70,37 | %70,18 | %70,18 | %66,01 | %74,35 | 0,7698 |
| Model A (`4 blok CNN`) | 0,6371 ± 0,0447 | %65,09 ± 2,71 yp | %64,53 ± 3,26 yp | %68,18 ± 3,25 yp | %51,94 ± 15,90 yp | %77,12 ± 9,45 yp | 0,7121 ± 0,0156 |
| Model B1 (`fc`) | 0,6741 ± 0,0167 | %67,75 ± 1,54 yp | %67,87 ± 1,00 yp | %65,77 ± 5,14 yp | %70,54 ± 11,34 yp | %65,20 ± 13,27 yp | 0,7558 ± 0,0021 |
| Model B2 (`layer4 + fc`) | 0,7966 ± 0,0128 | %79,79 ± 1,37 yp | %79,61 ± 1,22 yp | %81,15 ± 3,76 yp | %75,45 ± 2,20 yp | %83,77 ± 4,58 yp | 0,8952 ± 0,0174 |
| **Model B3 (tüm ağ)** | **0,8452 ± 0,0128** | **%84,66 ± 1,21 yp** | **%84,42 ± 1,30 yp** | **%87,81 ± 0,34 yp** | **%78,85 ± 3,36 yp** | %89,98 ± 0,75 yp | **0,9321 ± 0,0068** |

Hasta düzeyi olasılık ortalaması, B3'te görüntü düzeyi Macro-F1'i **+0,0316** (`0,8136 → 0,8452`) ve ROC-AUC'yi **+0,0282** (`0,9039 → 0,9321`) artırmıştır.

---

## 3. Hata Analizi ve Yorumlama (En İyi Model A vs Model B3)

Veri kullanım izni uyarınca bireysel hasta görüntüleri ve dosya adları yayımlanmamış; hata analizi aynı test tahminleri üzerinden anonim toplu göstergelerle üretilmiştir.

![Karışıklık Matrisleri](figures/ThyroidAI_Final_Karisiklik_Matrisleri.svg)

### 3.1 Karışıklık Matrisi ve Hata Asimetrisi (3 Seed Ortalaması, 2.094 Görüntü)

- **Model A:** `TN = 876,3`, `FP = 243,7`, `FN = 481,7`, `TP = 492,3` → malign görüntülerin neredeyse yarısını (`%49,5`) kaçırmakta ve tohumlar arasında çok yüksek duyarlılık dalgalanması göstermektedir (`%35,01` – `%64,58`, SS `14,84 yp`).
- **Model B3:** `TN = 973,7`, `FP = 146,3`, `FN = 238,7`, `TP = 735,3` → yanlış negatifleri (kaçırılan malign) yarıdan fazla azaltmıştır (`481,7 → 238,7`). Her iki modelde de **hata yönü ağırlıklı olarak yanlış negatif (FN > FP)** tarafındadır (`Model A`: 481,7 vs 243,7; `B3`: 238,7 vs 146,3). Bunun başlıca nedeni, geliştirme kümesindeki malign oranının (`%26,0`) resmî testteki malign oranından (`%46,5`) düşük olması ve model kalibrasyonunun benign tarafa eğilimli kalabilmesidir.

### 3.2 Eşleştirilmiş Hata Örtüşmesi (Model A ve B3 Aynı Örneklerde mi Yanılıyor?)

![Hata Örtüşmesi ve Yüksek Güvenli Hatalar](figures/ThyroidAI_Final_Hata_Ortusmesi.svg)

| Kategori (`2.094` test görüntüsü) | Seed 42 | Seed 123 | Seed 2026 | 3 Seed Ort. ± SS | Oran |
| --- | ---: | ---: | ---: | ---: | ---: |
| İkisi de doğru | 1.124 | 1.243 | 1.165 | 1.177,3 ± 60,5 | %56,2 |
| Yalnız Model A yanlış | 575 | 493 | 527 | 531,7 ± 41,2 | %25,4 |
| İkisi de yanlış | 217 | 160 | 204 | 193,7 ± 29,9 | %9,2 |
| Yalnız B3 yanlış | 178 | 198 | 198 | 191,3 ± 11,5 | %9,1 |
| — Ortak FP (ikisi de yanlış) | 39 | 70 | 63 | 57,3 ± 16,3 | — |
| — Ortak FN (ikisi de yanlış) | 178 | 90 | 141 | 136,3 ± 44,2 | — |

Ortak yanlışların (`193,7` görüntü) büyük bölümü (`136,3`, **%70,4**) her iki modelin de benign sandığı zorlu malign görüntülerdir (ortak FN). Öte yandan Model A'nın tek başına yaptığı hata sayısı (`531,7`), B3'ün tek başına yaptığı hatanın (`191,3`) **2,78 katıdır**.

### 3.3 Olasılık Güven Dağılımı ve Yüksek Güvenli Hatalar

| Model | Ort. `p(malign)` (TN / FP / FN / TP) | Yüksek güv. FP (`p ≥ 0,80`) | Yüksek güv. FN (`p ≤ 0,20`) |
| --- | --- | ---: | ---: |
| Model A | `0,342 / 0,580 / 0,378 / 0,602` | 5,0 ± 8,7 (FP'lerin %1,6'sı; benign'lerin %0,4'ü) | 21,0 ± 14,4 (FN'lerin %5,1'i; malign'lerin %2,2'si) |
| Model B3 | `0,080 / 0,748 / 0,258 / 0,845` | 58,0 ± 6,2 (FP'lerin %39,7'si; benign'lerin %5,2'si) | 89,0 ± 12,3 (FN'lerin %37,3'ü; malign'lerin %9,1'i) |

Model A sınırlı eğitim bütçesinde olasılıkları `0,5` civarına sıkıştırdığı için düşük keskinlikte ("çekingen") tahminler üretirken, B3 çok daha keskin ayrım yapmakta ancak yanıldığı durumlarda yüksek güvenle yanılmaktadır (`58,0` yüksek güvenli FP ve `89,0` yüksek güvenli FN).

### 3.4 Çoklu Görüntülü Hastalarda Tahmin Tutarsızlığı

Resmî testteki **707** çoklu görüntülü hastada (≥2 görüntü), farklı kesit/açılardan alınan görüntülere aynı modelin hem benign hem malign tahmin verdiği hasta oranı:
- **Model A:** `194,3 ± 23,9` hasta (**%27,5 ± 3,4 yp**)
- **Model B3:** `200,3 ± 5,8` hasta (**%28,3 ± 0,8 yp**)

Bu durum, aynı hastaya ait ultrason kesitlerinin görüntü kalitesi, açı ve nodül görünürlüğü bakımından belirgin değişkenlik taşıdığını ve tekil kare tahminlerinin hasta düzeyi birleştirme olmadan kırılgan olabildiğini göstermektedir.

---

## 4. Veri Sızıntısı ve Ön Eğitim Örtüşmeme Kontrolü

### 4.1 ThyroidXL İç Bölme Sızıntı Kontrolü (Otomatik Doğrulandı)

`src/thyroidai/data.py` ve `src/thyroidai/evaluate.py` tarafından `evaluate --final-test` çalışmasında doğrudan yürütülen kontroller:
- **Hasta kimliği kesişimi:** `train / validation / test` arasında **0** ortak hasta (`2.684 / 670 / 739`).
- **Dosya adı kesişimi:** geliştirme ve resmî test kümeleri arasında **0** ortak dosya adı.
- **Ham dosya SHA-256 kesişimi:** `9.541` geliştirme ve `2.094` resmî test PNG görüntüsünün tamamı açılarak okunabilirlik ve bölümler arası birebir SHA-256 çakışması denetlenmiştir (**0** birebir kopya, **0** okunamayan dosya).
- **Ön işleme ve sınıf ağırlığı:** `StandardScaler` (baseline) ve ters frekans sınıf ağırlıkları (Model A/B) yalnızca eğitim kümesinden (`7.633` görüntü) hesaplanmıştır; veri artırma yalnızca eğitimde uygulanmıştır.

### 4.2 ImageNet-1K (Model B Ön Eğitim) – ThyroidXL Resmî Test Örtüşmeme Kontrolü

Model B için kullanılan `torchvision.models.ResNet18_Weights.IMAGENET1K_V1` [5] ağırlıklarının ön eğitim verisi ile ThyroidXL resmî test örneklerinin örtüşmediği aşağıdaki üç bağımsız kaynak/köken (provenance) kanıtıyla incelenmiştir:

1. **Kronolojik ayrım:** `IMAGENET1K_V1` ağırlıkları **ILSVRC-2012 (ImageNet-1K)** veri seti üzerinde eğitilmiştir [3], [4]. ThyroidXL ise VNPT-AI araştırma ekibi tarafından derlenip **MICCAI 2025**’te yayımlanan güncel klinik veri setidir [1], [2]. Kronolojik ayrım ve kaynak kökeni açısından pratik olarak örtüşme beklenmemektedir.
2. **Alan ve görüntüleme modalitesi ayrımı:** ImageNet-1K, WordNet hiyerarşisine dayanan 1.000 genel doğal nesne/sahne kategorisinden oluşur; patoloji doğrulamalı klinik B-mode tiroid ultrasonografisi sınıfı içermez.
3. **Erişim ve toplanma yöntemi ayrımı:** ImageNet-1K açık web kaynaklı fotoğraflardan derlenmiştir; ThyroidXL ise tek bir hastane merkezinden toplanan, kamuya açık olmayan ve **izinli (gated)** erişimle sunulan anonim klinik ultrason görüntülerinden oluşur.

**Kontrolün kapsamı (açık sınırlılık):** Bu değerlendirme kaynak dokümantasyonu, toplanma tarihi, modalite ve erişim kısıtlarına dayalı bir **köken (provenance) kontrolüdür**. ImageNet-1K’nin yaklaşık 1,28 milyon ham görüntüsü yerel ortama indirilmediği için ThyroidXL’in 2.094 test görüntüsüyle piksel veya hash düzeyinde birebir çapraz tarama yapılmamıştır; bununla birlikte yukarıdaki üç yapısal ayrım örtüşme olasılığını pratik olarak dışlamaktadır.

---

## 5. Araştırma Sorusunun Gerekçeli Yanıtı ve Sınırlılıklar

**Aktarım öğrenmesi yardımcı oldu mu?** Evet — ancak **omurganın ince ayarlanması (B2 ve B3) kritik olmuştur.**
- Yalnızca doğrusal başlığın eğitildiği dondurulmuş omurgalı **B1** (`Test Macro-F1 = 0,6572 ± 0,0101`), doğal görüntülerden gelen ImageNet özniteliklerinin ham hâlde ultrason dokusunu sınırlı temsil etmesi nedeniyle basit 32×32 lojistik regresyonun (`0,6689`) hafifçe gerisinde kalmıştır.
- Son blok çözülünce (**B2**) Macro-F1 **0,7701 ± 0,0218**’e (+0,1130 vs B1; +0,1327 vs Model A), tüm ağ küçük öğrenme oranlarıyla (`1e-4 / 1e-5`) ince ayarlanınca (**B3**) **0,8136 ± 0,0123**’e (+0,1565 vs B1; +0,1763 vs Model A) ve ROC-AUC **0,9039 ± 0,0056**’ya yükselmiştir.
- **Şaşırtıcı ama dürüst bulgu:** Sıfırdan eğitilen 4 bloklu özel CNN (**Model A**, `0,6374 ± 0,0503`), geliştirme kümesinde lojistik regresyonu geçmesine (`0,6311` vs `0,6100`) rağmen sınıf oranının kaydığı resmî testte (`%26,0 → %46,5` malign) yüksek tohum varyansı nedeniyle lojistik regresyonun (`0,6689`) gerisinde kalmıştır. Bu, sınırlı eğitim bütçesinde (en çok 15 epoch) sıfırdan derin ağ eğitiminin eşik ve dağılım kayması duyarlılığını açıkça göstermektedir.
- **Sınırlılıklar:**
  1. Model A (4 blok özel CNN, `389.410` param.) ile Model B (ResNet-18, `11,18M` param.) mimari kapasite bakımından da farklıdır; bu nedenle performans farkı yalnızca ön eğitim etkisine nedensel olarak atfedilemez (ablation için `ResNet18(weights=None)` ileride eklenebilir).
  2. ThyroidXL tek merkezli ve tek cihaz/protokol dağılımına sahiptir; geliştirme (`%26,0` malign) ve resmî test (`%46,5` malign) arasındaki sınıf ön olasılığı farkı model eşiklerini doğrudan etkilemektedir.
  3. Model A ve Model B farklı dizüstü GPU’larda (RTX 4060 vs RTX 3050) eğitilmiştir; adil bütçe epoch üst sınırı (15 epoch) üzerinden kurulmuştur.
  4. Bu çalışma yalnızca akademik bir değerlendirmedir; klinik tanı amacıyla kullanılamaz.
  5. Yakın kopya (perceptual similarity) ve görüntü üstü ultrason işaretleri (caliper/overlay) için otomatik tarama bu sürümde uygulanmamış; bütünlük kontrolü dosya okunabilirliği, hasta/dosya adı kesişimi ve birebir SHA-256 düzeyinde gerçekleştirilmiştir.

---

## Kaynakça (IEEE)

[1] V. H. Duong vd., “ThyroidXL: Advancing Thyroid Nodule Diagnosis with an Expert-Labeled, Pathology-Validated Dataset,” in *Proc. MICCAI*, 2025, doi: `10.1007/978-3-032-05182-0_60`.

[2] VNPT-AI, “ThyroidXL (Dataset),” Hugging Face, rev. `b15fe293bd74f1a8a4f05bf88bcdf06a1934125f`. [Çevrimiçi]. Erişim: https://huggingface.co/datasets/VNPT-AI/ThyroidXL

[3] O. Russakovsky vd., “ImageNet Large Scale Visual Recognition Challenge,” *Int. J. Comput. Vis.*, c. 115, s. 3, ss. 211–252, Ara. 2015, doi: `10.1007/s11263-015-0816-y`.

[4] K. He, X. Zhang, S. Ren ve J. Sun, “Deep Residual Learning for Image Recognition,” in *Proc. IEEE CVPR*, 2016, ss. 770–778, doi: `10.1109/CVPR.2016.90`.

[5] PyTorch Contributors, “ResNet18 — Torchvision Models (`ResNet18_Weights.IMAGENET1K_V1`),” [Çevrimiçi]. Erişim: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html

[6] F. Pedregosa vd., “Scikit-learn: Machine Learning in Python,” *J. Mach. Learn. Res.*, c. 12, ss. 2825–2830, 2011.
