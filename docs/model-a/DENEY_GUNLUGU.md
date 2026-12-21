# ThyroidAI · Model A Deney ve Uygulama Günlüğü

Başlangıç: 21 Aralık 2026 · Son güncelleme: 21 Aralık 2026 · Dal: `model-a` · Sorumlu: Hogır Tasman

Bu günlük, `model-a` dalında yapılan ortam kurulumunu, kod geliştirme adımlarını, veri doğrulamasını, sentetik ve gerçek pilot ölçümlerini, manuel ayar aramasını (A1/A2/A3) ve seçilen yapılandırmanın üç seed (`42`, `123`, `2026`) doğrulama eğitimlerini eksiksiz biçimde kaydeder. Tüm ölçümler yerel RTX 4060 terminal çıktıları ve JSON kayıtlarına dayanır. [Model A görev planı](BILINMESI_GEREKENLER.md)

---

## 1. Depo, Protokol ve Ortak Sözleşme

- PDF proje önerisi, [README.md](../../README.md), [configs/experiment.yaml](../../configs/experiment.yaml), [DATA_GOVERNANCE.md](../DATA_GOVERNANCE.md), [EXPERIMENT_PROTOCOL.md](../EXPERIMENT_PROTOCOL.md) ve [BILINMESI_GEREKENLER.md](BILINMESI_GEREKENLER.md) incelendi.
- `origin/main` ortak teslim planı (`docs/FET312_DENEY_VE_TESLIM_PLANI.md`) ve `origin/model-b` ortak veri/değerlendirme modülleri (`data.py`, `transforms.py`, `evaluate.py`, `ORTAK_TEST.md`) ile tam uyumluluk doğrulandı:
  - **Sabitlenmiş HF revizyonu:** `b15fe293bd74f1a8a4f05bf88bcdf06a1934125f`
  - **Ortak geliştirme manifest SHA-256:** `21847fd926745861ea0e2b7c2124f95824137087ba8b59283bfc6059753a4456`
  - **Kilit sonrası resmî test CSV sözleşmesi:** `a-42.csv`, `a-123.csv`, `a-2026.csv` (`file,prediction,probability_malignant`)
- Yerel `model-a` dalı `origin/model-a` ile `2e27b41` commit’ine fast-forward eşitlendi.

---

## 2. Donanım ve Python / CUDA Ortam Kurulumu

- **GPU:** `NVIDIA GeForce RTX 4060 Laptop GPU` (8.188 MiB VRAM, sürücü `610.78`, Windows).
- **Sistem Python:** `Python 3.14.8` (`C:\Users\HOGIR\AppData\Local\Python\bin\python.exe`). İlk kontrolde sistemde CPU-only `torch 2.15.0+cpu` bulunduğu ve `torchvision` eksik olduğu tespit edildi.
- Proje dizininde izole `.venv` sanal ortamı açıldı ve CUDA 12.8 destekli paketler kuruldu:
  - `torch 2.11.0+cu128` (`model-b` ile aynı sürüm)
  - `torchvision 0.26.0+cu128` (`model-b` ile aynı sürüm)
  - `Pillow 13.0.0`, `PyYAML 6.0.5`, `scikit-learn 1.10.0`, `matplotlib 3.11.2`, `huggingface_hub 2.8.0`, `ipykernel 7.4.0`, `nbformat 5.11.1`
- Doğrulama: `torch.cuda.is_available() == True` → `NVIDIA GeForce RTX 4060 Laptop GPU`.
- Bağımlılıklar [requirements.txt](../../requirements.txt) dosyasına eklendi.

---

## 3. Geliştirilen Modüller ve Teslim Notebook’u

[configs/experiment.yaml](../../configs/experiment.yaml) dosyasına mevcut ortak ayarlar korunarak `model_a.depth_options`, `model_a.trials` (`a1`, `a2`, `a3`) ve `pilot.epochs: 2` eklendi.

| Dosya | Görev |
| --- | --- |
| [src/thyroidai/data.py](../../src/thyroidai/data.py) | `model-b` ile birebir aynı manifest SHA-256’yı üreten COCO okuyucu, `Random(42)` hasta bazlı katmanlı %20 ayrım, görüntü okunabilirlik ve bölüm arası SHA-256 sızıntı denetimi. |
| [src/thyroidai/transforms.py](../../src/thyroidai/transforms.py) | En-boy oranı korunmuş `224×224` RGB letterbox, sabit ImageNet `mean/std`; train’de hafif artırma (`p=0.5` yatay çevirme, `±7°` dönüş, `%3` öteleme, `0.08` parlaklık/kontrast), val/test deterministik. |
| [src/thyroidai/download.py](../../src/thyroidai/download.py) | Sabitlenmiş 40 karakterli HF revizyonundan yetkili geliştirme verisi indirici. |
| [src/thyroidai/model_a.py](../../src/thyroidai/model_a.py) | Rastgele başlangıçlı özel CNN (`Conv3x3(bias=False) → BN → ReLU → MaxPool2d(2)` blokları + `AdaptiveAvgPool2d(1) → Flatten → Dropout(0.3) → Linear(C, 2)`) ve `summarize_architecture`. |
| [src/thyroidai/training_a.py](../../src/thyroidai/training_a.py) | AdamW (`weight_decay=1e-4`), train-only inverse-frequency ağırlıklı CE (`w_0 = 0,6758`, `w_1 = 1,9217`), CUDA AMP, `patience=4`, `min_delta=0.001`, checkpoint seçimi `(val_macro_f1, -val_loss, erken epoch)`. |
| [src/thyroidai/train_a.py](../../src/thyroidai/train_a.py) | Pilot, A1/A2/A3 arama, final seed koşuları ve `--summary-only` CLI girişi. |
| [src/thyroidai/infer_a.py](../../src/thyroidai/infer_a.py) | Üç final seed checkpoint doğrulaması (`--verify`) ve yalnızca ekip kilidi sonrası ortak test CSV üretimi (`--predict-test`). |
| [src/thyroidai/plot_a.py](../../src/thyroidai/plot_a.py) | Ham görüntü içermeyen toplu eğri/bar grafikleri ve 3 seed `ort. ± örnek SS` özeti. |
| [notebooks/YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_2.ipynb](../../notebooks/YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_2.ipynb) | Yerel RTX 4060 ve Colab uyumlu çalıştırılabilir Model A teslim notebook’u. |

---

## 4. Koddan Ölçülen Mimari Özeti ve Parametre Doğrulaması

`python -m thyroidai.train_a --summary-only` çıktısı protokoldeki teorik sayılarla birebir eşleşti (giriş `[1, 3, 224, 224]`):

### 3 Bloklu Varyant (`32 → 64 → 128`) — Toplam / Eğitilebilir: **93.730**

| Katman / Blok | Çıkış Şekli | Eğitilebilir Parametre |
| --- | --- | ---: |
| `block1` | `[1, 32, 112, 112]` | 928 |
| `block2` | `[1, 64, 56, 56]` | 18.560 |
| `block3` | `[1, 128, 28, 28]` | 73.984 |
| `adaptive_avg_pool` | `[1, 128, 1, 1]` | 0 |
| `flatten` | `[1, 128]` | 0 |
| `dropout` | `[1, 128]` | 0 |
| `classifier` | `[1, 2]` | 258 |

### 4 Bloklu Varyant (`32 → 64 → 128 → 256`) — Toplam / Eğitilebilir: **389.410**

| Katman / Blok | Çıkış Şekli | Eğitilebilir Parametre |
| --- | --- | ---: |
| `block1` | `[1, 32, 112, 112]` | 928 |
| `block2` | `[1, 64, 56, 56]` | 18.560 |
| `block3` | `[1, 128, 28, 28]` | 73.984 |
| `block4` | `[1, 256, 14, 14]` | 295.424 |
| `adaptive_avg_pool` | `[1, 256, 1, 1]` | 0 |
| `flatten` | `[1, 256]` | 0 |
| `dropout` | `[1, 256]` | 0 |
| `classifier` | `[1, 2]` | 514 |

---

## 5. Sentetik Duman Testi ve Gerçek Veri Doğrulaması

1. **Sentetik GPU Duman Testi (veri inerken):** Geçici dizinde 40 sentetik PNG (20 hasta, 2 sınıf) ile A1 ve A2’nin 2’şer epoch CUDA AMP eğitim/doğrulama, checkpoint ve grafik üretimi RTX 4060 üzerinde hatasız geçti (A1: 1,28 sn, 171,2 MiB; A2: 1,09 sn, 189,7 MiB).
2. **ThyroidXL Yerleştirme ve Bütünlük Denetimi:** İndirilen `ThyroidXL` klasörü `data/raw/ThyroidXL` altına taşındı (`.gitignore` kapsamında). `prepare_split` ile tüm **9.541** geliştirme PNG’si tek tek açılarak okunabilirlik ve bölüm arası SHA-256 çakışma denetiminden geçirildi (5 dk 27 sn, sıfır hata):
   - **Train:** 7.633 görüntü / 2.684 hasta (`5.647` benign, `1.986` malign) → sınıf ağırlıkları `w_0 = 0,6758`, `w_1 = 1,9217`
   - **Validation:** 1.908 görüntü / 670 hasta (`1.405` benign, `503` malign)
   - **Ortak Manifest SHA-256:** `21847fd926745861ea0e2b7c2124f95824137087ba8b59283bfc6059753a4456` (**Model B ile birebir eşleşti**).
   - **Resmî Test:** Açılmadı, ortak final kilit aşamasına bırakıldı.

---

## 6. Gerçek Pilot Ölçümü (`runs/a2-pilot-42`)

```powershell
$env:PYTHONPATH = "src"
& .\.venv\Scripts\python.exe -m thyroidai.train_a --trial a2 --seed 42 --batch-size 16 --pilot --skip-image-validation --output runs/a2-pilot-42
```

- **Ayar:** A2 (4 blok, 389.410 parametre), `lr=1e-3`, batch `16`, AMP açık, seed `42`, 2 epoch.
- **Süre:** Toplam **243,47 sn (~4 dk 3 sn)** (Epoch 1: 76,55 sn, Epoch 2: 166,92 sn) → 15 epoch üst sınırı için RTX 4060’ta bütçe rahatlıkla uygun.
- **Tepe CUDA Belleği:** **344,9 MiB** tahsis / **560,0 MiB** rezervasyon (8.188 MiB VRAM’in ~%7’si).
- **Ölçüm:** Epoch 1 Val Macro-F1 **0,5949** (loss 0,6621, ROC-AUC 0,6627), Epoch 2 Val Macro-F1 **0,5888** (loss 0,6718).

---

## 7. Manuel Ayar Araması (Seed 42: A1 / A2 / A3)

Tüm arama koşuları aynı hasta bazlı ayrımda (`manifest_sha256: 21847fd9...`), batch `16`, AdamW (`weight_decay=1e-4`), CUDA AMP, en çok `15` epoch, `patience=4`, `min_delta=0.001` ile çalıştırıldı.

### Arama Karşılaştırma Tablosu

| Deneme | Bloklar | Parametre | LR | Seçilen / Toplam Epoch | Val Macro-F1 | Val Loss | Val Doğruluk | Val Malign Precision | Val Malign Recall | Val Özgüllük | Val ROC-AUC | Süre (sn) | Tepe CUDA (MiB) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A1** | `32→64→128` | 93.730 | `1e-3` | 2 / 6 | 0,5828 | 0,6654 | %63,78 | %36,80 | %52,09 | %67,97 | 0,6429 | 724,53 | 327,1 / 520,0 |
| **A2** | `32→64→128→256` | 389.410 | `1e-3` | **4 / 8** | **0,6186** | **0,6626** | **%73,58** | **%49,86** | %34,39 | **%87,62** | **0,6894** | 535,65 | 344,9 / 560,0 |
| **A3** | `32→64→128→256` | 389.410 | `3e-4` | 1 / 5 | 0,6028 | 0,6684 | %70,13 | %42,64 | %38,57 | %81,42 | 0,6590 | 348,96 | 344,9 / 560,0 |

- **Adım 1 (Derinlik Seçimi — A1 vs A2):** 4 bloklu **A2** (`0,6186`), 3 bloklu **A1**’i (`0,5828`) **+0,0358** Val Macro-F1 farkıyla geçti → A3 için 4 blok seçildi.
- **Adım 2 (Öğrenme Hızı Seçimi — A2 vs A3):** 4 blokta `lr=1e-3` (**A2**, `0,6186`, val loss `0,6626`), `lr=3e-4`’ü (**A3**, `0,6028`, val loss `0,6684`) **+0,0158** Val Macro-F1 ile geçti.
- **Kilitlenen Final Model A Ayarı:** **4 blok (`32→64→128→256`, 389.410 parametre), `lr=1e-3`, `dropout=0.3`, `weight_decay=1e-4`, `batch_size=16`, AMP açık.**

[A1/A2/A3 doğrulama karşılaştırması](figures/ThyroidAI_ModelA_Arama_Karsilastirmasi.svg) · [A1/A2/A3 eğitim/doğrulama eğrileri](figures/ThyroidAI_ModelA_Arama_Egitim_Egrileri.svg)

### A1 · Epoch Ölçümleri (`runs/a1-42`)

| Epoch | Train Loss | Val Loss | Train Macro-F1 | Val Macro-F1 | Val Malign Recall | Val ROC-AUC | Süre (sn) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0,6917 | 0,6716 | 0,5298 | 0,5780 | %43,34 | 0,6362 | 200,16 |
| **2** | **0,6853** | **0,6654** | **0,5365** | **0,5828** | **%52,09** | **0,6429** | 144,08 |
| 3 | 0,6797 | 0,6618 | 0,5491 | 0,5358 | %71,37 | 0,6507 | 174,61 |
| 4 | 0,6792 | 0,6890 | 0,5539 | 0,4994 | %8,95 | 0,6606 | 82,22 |
| 5 | 0,6795 | 0,6591 | 0,5536 | 0,5755 | %53,68 | 0,6554 | 61,30 |
| 6 | 0,6770 | 0,6853 | 0,5551 | 0,5664 | %21,07 | 0,6700 | 62,16 |

### A2 · Epoch Ölçümleri (`runs/a2-42` · Aynı zamanda Final Seed 42)

| Epoch | Train Loss | Val Loss | Train Macro-F1 | Val Macro-F1 | Val Malign Recall | Val ROC-AUC | Süre (sn) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0,6966 | 0,6621 | 0,5281 | 0,5949 | %51,09 | 0,6627 | 63,54 |
| 2 | 0,6868 | 0,6718 | 0,5450 | 0,5888 | %48,71 | 0,6439 | 65,07 |
| 3 | 0,6859 | 0,7014 | 0,5418 | 0,3334 | %93,44 | 0,6461 | 67,02 |
| **4** | **0,6745** | **0,6626** | **0,5612** | **0,6186** | **%34,39** | **0,6894** | 70,38 |
| 5 | 0,6675 | 1,0062 | 0,5735 | 0,2110 | %100,00 | 0,6946 | 69,99 |
| 6 | 0,6597 | 0,6777 | 0,5829 | 0,4467 | %89,66 | 0,7100 | 66,54 |
| 7 | 0,6492 | 0,8068 | 0,5990 | 0,3129 | %93,24 | 0,6548 | 66,85 |
| 8 | 0,6396 | 0,8621 | 0,6145 | 0,2288 | %97,61 | 0,6584 | 66,26 |

### A3 · Epoch Ölçümleri (`runs/a3-42`)

| Epoch | Train Loss | Val Loss | Train Macro-F1 | Val Macro-F1 | Val Malign Recall | Val ROC-AUC | Süre (sn) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **0,6879** | **0,6684** | **0,5415** | **0,6028** | **%38,57** | **0,6590** | 69,17 |
| 2 | 0,6701 | 0,6360 | 0,5723 | 0,5507 | %75,55 | 0,7008 | 69,98 |
| 3 | 0,6459 | 0,7784 | 0,5997 | 0,2794 | %97,22 | 0,6915 | 71,02 |
| 4 | 0,6335 | 0,6416 | 0,6145 | 0,5779 | %71,57 | 0,6937 | 70,64 |
| 5 | 0,6347 | 1,0120 | 0,6177 | 0,2124 | %99,40 | 0,6834 | 68,15 |

---

## 8. Seçilen Model A · Final Üç Seed Eğitimleri (`42`, `123`, `2026`)

Seçilen A2 yapılandırması (`4 blok`, `lr=1e-3`, 389.410 parametre) ile `seed=42` (`runs/a2-42`), `seed=123` (`runs/final-123`) ve `seed=2026` (`runs/final-2026`) tamamlandı.

### Seed 123 · Epoch Ölçümleri (`runs/final-123`)

| Epoch | Train Loss | Val Loss | Train Macro-F1 | Val Macro-F1 | Val Malign Recall | Val ROC-AUC | Süre (sn) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0,6957 | 0,6657 | 0,5329 | 0,5581 | %57,26 | 0,6453 | 65,91 |
| 2 | 0,6848 | 0,6857 | 0,5466 | 0,3571 | %93,64 | 0,6614 | 66,82 |
| 3 | 0,6757 | 0,7072 | 0,5572 | 0,2882 | %97,02 | 0,6548 | 68,27 |
| **4** | **0,6628** | **0,6334** | **0,5807** | **0,6282** | **%59,64** | **0,6984** | 70,28 |
| 5 | 0,6482 | 0,8012 | 0,6006 | 0,2834 | %97,81 | 0,7060 | 69,83 |
| 6 | 0,6384 | 0,6323 | 0,6132 | 0,5924 | %74,35 | 0,7154 | 13711,97* |
| 7 | 0,6354 | 0,6917 | 0,6107 | 0,4568 | %90,46 | 0,7123 | 59,27 |
| 8 | 0,6345 | 0,6617 | 0,6180 | 0,5314 | %83,50 | 0,7158 | 66,93 |

*\*Not: 6. epoch sırasında bilgisayar bir süre uyku moduna geçtiği için duvar saati sayacı (`perf_counter`) uyku süresini de içermiştir. Diğer 7 epoch’un aktif ortalaması **66,76 sn/epoch** olup 8 epoch’luk aktif eğitim süresi yaklaşık **~9 dk**’dır.*

### Seed 2026 · Epoch Ölçümleri (`runs/final-2026`)

| Epoch | Train Loss | Val Loss | Train Macro-F1 | Val Macro-F1 | Val Malign Recall | Val ROC-AUC | Süre (sn) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0,6947 | 0,7037 | 0,5324 | 0,2255 | %98,81 | 0,5237 | 150,76 |
| 2 | 0,6883 | 0,6652 | 0,5354 | 0,5052 | %81,31 | 0,6563 | 155,62 |
| 3 | 0,6798 | 0,6482 | 0,5451 | 0,5863 | %59,24 | 0,6770 | 246,85 |
| 4 | 0,6782 | 0,6721 | 0,5551 | 0,5710 | %25,45 | 0,6905 | 203,30 |
| **5** | **0,6683** | **0,6244** | **0,5781** | **0,6466** | **%50,89** | **0,7325** | 239,41 |
| 6 | 0,6517 | 0,6091 | 0,6003 | 0,6218 | %73,16 | 0,7365 | 216,19 |
| 7 | 0,6467 | 0,7839 | 0,5946 | 0,2997 | %97,61 | 0,7168 | 170,58 |
| 8 | 0,6377 | 0,6639 | 0,6110 | 0,6405 | %48,31 | 0,7220 | 168,86 |
| 9 | 0,6305 | 0,6105 | 0,6207 | 0,6443 | %61,03 | 0,7314 | 60,59 |

### Üç Seed Doğrulama Özeti (Görüntü Düzeyi, `n=3`, Örnek Standart Sapma)

| Seed | Dizin | Seçilen / Toplam Epoch | Val Macro-F1 | Val Doğruluk | Dengeli Doğruluk | Malign Precision | Malign Recall | Özgüllük | ROC-AUC | Karışıklık Matrisi `[[TN, FP], [FN, TP]]` |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | `runs/a2-42` | 4 / 8 | 0,6186 | %73,58 | %61,00 | %49,86 | %34,39 | %87,62 | 0,6894 | `[[1231, 174], [330, 173]]` |
| 123 | `runs/final-123` | 4 / 8 | 0,6282 | %67,71 | %65,12 | %42,08 | %59,64 | %70,60 | 0,6984 | `[[992, 413], [203, 300]]` |
| 2026 | `runs/final-2026` | 5 / 9 | 0,6466 | %71,80 | %65,09 | %46,80 | %50,89 | %79,29 | 0,7325 | `[[1114, 291], [247, 256]]` |
| **Ort. ± SS** | **3 Seed** | — | **0,6311 ± 0,0142** | **%71,03 ± 3,01 yp** | **%63,74 ± 2,37 yp** | **%46,24 ± 3,92 yp** | **%48,31 ± 12,82 yp** | **%79,17 ± 8,51 yp** | **0,7068 ± 0,0228** | — |

[Final 3 seed eğitim ve doğrulama eğrileri](figures/ThyroidAI_ModelA_Final_3Seed_Egitim_Egrileri.svg)

**Bilimsel Gözlem:**
- Sıfırdan eğitilen 4 bloklu Model A, sınırlı eğitim bütçesinde (15 epoch) `ROC-AUC = 0,7068 ± 0,0228` ile anlamlı bir ayrım sinyali öğrenmektedir; ancak sınıf ağırlıklı kayıp altında epoch’lar arasında karar eşiği kaynaklı belirgin doğrulama dalgalanması (özellikle `recall_malignant` ve `specificity` arasında sert salınımlar) gözlenmiştir.
- Doğrulama aşamasında Model A (`0,6311 ± 0,0142`), yalnız başlığı eğitilen dondurulmuş omurgalı Model B1’in (`0,6142 ± 0,0245`) hafifçe üzerinde yer alırken, ince ayarlı ResNet-18 senaryoları B2 (`0,7670 ± 0,0344`) ve B3’ün (`0,8038 ± 0,0048`) belirgin biçimde gerisindedir. Kesin karşılaştırma ekip kilidi sonrası **resmî test** üzerinde yapılacaktır.

---

## 9. Checkpoint Doğrulaması ve Ortak Test Öncesi Durum

21 Aralık 2026’da `python -m thyroidai.infer_a --verify` ile üç final checkpoint test verisine dokunulmadan doğrulandı:

| Seed | Koşu Dizini | Seçilen Epoch | Val Macro-F1 | Checkpoint SHA-256 |
| ---: | --- | ---: | ---: | --- |
| 42 | `runs/a2-42` | 4 | 0,6186 | `4efb36ef42909d5441b0ed1308d5d2d177a163ccbe93aa9b0613206d40ceeba8` |
| 123 | `runs/final-123` | 4 | 0,6282 | `e16a5fe70004dc8ef6946042ce3a4cbfe3056474f90a5c45af110726df18181b` |
| 2026 | `runs/final-2026` | 5 | 0,6466 | `417d4f87b079bc7a5e185903bb283e36e36cc0be565fa03720ef0251ef50d50f` |

- Üç checkpoint’te ortak geliştirme manifesti (`21847fd926745861ea0e2b7c2124f95824137087ba8b59283bfc6059753a4456`), mimari (`[32, 64, 128, 256]`), öğrenme hızı (`0,001`), parametre sayısı (`389.410`) ve `state_dict` bütünlüğü doğrulandı.
- Tüm `.pt` checkpoint dosyaları, `runs/` klasörü ve `data/raw/ThyroidXL` **yerelde tutulur** (`.gitignore` ile korunur).

### Ekip Ayarları Kilitlediğinde Çalıştırılacak Tek Final Test Komutu

Ekip Baseline, Model A ve Model B ayarlarını kilitleyip ortak resmî test aşamasına geçtiğinde, Model A’nın `evaluate.py` ile uyumlu 3 tahmin CSV’si (`a-42.csv`, `a-123.csv`, `a-2026.csv`) şu tek komutla üretilecektir:

```powershell
$env:PYTHONPATH = "src"
& .\.venv\Scripts\python.exe -m thyroidai.infer_a --predict-test `
  --run-42 runs/a2-42 --run-123 runs/final-123 --run-2026 runs/final-2026 `
  --output-dir runs/final-inputs
```
