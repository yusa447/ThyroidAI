# ThyroidAI · Model B deney günlüğü

16 Aralık 2026’da başlatıldı · Son güncelleme 17 Aralık 2026 · Dal: `model-b`

Bu günlük Windows üzerinde yürütülen Model B deneyinin kurulumunu, veri hazırlığını ve eğitim sonuçlarını kaydeder. Ölçümler yerel terminal çıktılarına dayanır. [Model B görev planı](BILINMESI_GEREKENLER.md) · [Sunum notları](SUNUM_NOTLARI.md)

## 1. Ortam ve veri

- Python 3.11.9, proje içindeki `.venv`. RTX 3050 Laptop GPU, 4 GB VRAM, Windows, PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`. Kurulum sonunda `torch.cuda.is_available()` sonucu `True`.
- İlk kontrolde Python 3.11 ortamında `torchvision` eksikti. Uyumlu CUDA paketleri proje ortamına kuruldu. `requirements.txt` başarıyla kuruldu.
- ThyroidXL geliştirme bölümü Hugging Face üzerinden, veri revizyonu sabitlenerek `data/raw/ThyroidXL` altına indirildi. İlk kontrolde 5.985 görüntü bulunuyordu ve anotasyon dosyası eksikti. Aynı hedefe `snapshot_download` ile devam edildi. Son kontrolde 9.541 görüntü ve `train/train_annotations.json` doğrulandı. Kullanılan revizyon yerel `.thyroidxl_revision` dosyasına yazıldı.
- Hasta bazlı ortak ayrım logda doğrulandı. Eğitimde 7.633 görüntü / 2.684 hasta, doğrulamada 1.908 görüntü / 670 hasta var. Eğitimde benign/malign görüntü sayısı 5.647/1.986, doğrulamada 1.405/503. Resmî test ortak final aşamasına ayrıldı.

## 2. B1 pilotu ve seed 42 koşusu

```powershell
$env:PYTHONPATH = "src"
python -m thyroidai.train_b --pilot --seed 42 --batch-size 16 --output runs/b1-pilot
python -m thyroidai.train_b --scenario b1 --seed 42 --batch-size 16 --output runs/b1-42
```

- **Pilot** iki epoch ve yaklaşık 4 dk 14 sn. Doğrulama Macro-F1 sırası 0,5585 → 0,5971.
- **Asıl B1** üç epoch ve yaklaşık 3 dk 27 sn (epoch süreleri toplamı). ResNet-18, ImageNet1K V1 ağırlıklarıyla başladı ve yalnız `fc` eğitildi (1.026/11.177.538 parametre, başlık LR 1e-3). En iyi checkpoint 3. epoch’ta `runs/b1-42/best.pt` olarak kaydedildi. Doğrulama Macro-F1 **0,6415**, doğruluk **%69,44**, malign duyarlılığı **%58,85**.


### B1 · Epoch ölçümleri

| Epoch | Eğitim kaybı | Doğrulama kaybı | Eğitim Macro-F1 | Doğrulama Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,7052 | 0,6388 | 0,5413 | 0,5585 |
| 2 | 0,6619 | 0,6797 | 0,5806 | 0,5971 |
| 3 | 0,6643 | 0,6193 | 0,5806 | 0,6415 |

## 3. B2 · seed 42

B2, asıl B1 checkpoint’inden başladı. `layer4` ve `fc` açıldı (8.394.754/11.177.538 eğitilebilir parametre). Batch 16, AMP açık, başlık LR 3e-4, omurga LR 1e-4, en çok 12 epoch, erken durdurma sabrı 4.

İlk koşu `runs/b2-42` klasörüne yazıldı ve 7 epoch sonrasında 8. epoch sırasında `CUDA illegal memory access` ile kesildi. Aynı anda başka bir GPU işi açıktı, hatanın doğrudan nedeni doğrulanmadı. O iş durdurulduktan sonra aynı B1 checkpoint’i, tohum ve batch ile ayrı dizinde baştan çalıştırıldı.

```powershell
python -m thyroidai.train_b --scenario b2 --seed 42 --batch-size 16 --b1-checkpoint runs/b1-42/best.pt --output runs/b2-42-retry
```

Tekrar koşusu 10 epoch’ta sona erdi. Epoch süreleri toplamı **12 dk 20 sn**, B1 ile birlikte yaklaşık **15 dk 46 sn**. Logdaki tepe PyTorch CUDA ayrılan bellek 220,3 MiB, ayrılmış alan 294,0 MiB.

| Epoch | Eğitim kaybı | Doğrulama kaybı | Eğitim Macro-F1 | Doğrulama Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,6607 | 0,5180 | 0,6249 | 0,6800 |
| 2 | 0,5205 | 0,4698 | 0,7060 | 0,7336 |
| 3 | 0,4664 | 0,5303 | 0,7469 | 0,6706 |
| 4 | 0,4346 | 0,4687 | 0,7681 | 0,7594 |
| 5 | 0,4072 | 0,4581 | 0,7843 | 0,7238 |
| **6** | **0,3803** | **0,4679** | **0,7924** | **0,7965** |
| 7 | 0,3590 | 0,5252 | 0,8113 | 0,6875 |
| 8 | 0,3206 | 0,4544 | 0,8324 | 0,7848 |
| 9 | 0,2931 | 0,5146 | 0,8452 | 0,7599 |
| 10 | 0,2910 | 0,5201 | 0,8525 | 0,7612 |

- **Seçilen checkpoint** 6. epoch, `runs/b2-42-retry/best.pt`. Doğrulama Macro-F1 **0,7965**, doğruluk **%84,28**, malign precision **%70,51**, malign duyarlılığı **%69,38** (349/503). Doğrulama çoğunluk sınıfı referansı %73,64 doğruluk. B2, B1’e göre yaklaşık **0,1550 Macro-F1** artışı gösterdi.
- **Aşırı öğrenme belirtisi** 6–10. epoch arasında eğitim Macro-F1’i 0,7924’ten 0,8525’e çıkarken doğrulama Macro-F1’i 0,7965’ten 0,7612’ye geriledi. Doğrulama performansı dalgalıydı. Checkpoint, önceden belirlenen doğrulama Macro-F1 ölçütüyle seçildi.
- **Grafik** `ThyroidAI_B2_Seed42_Egitim_Grafigi.png`. Eğitim/doğrulama kaybı ve Macro-F1 eğrileri, seçilen 6. epoch işaretiyle hazırlandı. Kaynak koşu `runs/b2-42-retry/history.json`.
- Bu metrikler tek tohumun doğrulama sonuçlarıdır. Nihai karşılaştırma üç tohum tamamlandıktan ve resmî test açıldıktan sonra yapılacak.

## 4. B3 · seed 42

B3, B2 ile aynı B1 checkpoint’i ve hasta bazlı veri ayrımıyla başladı. ResNet-18'in tüm 11.177.538 parametresi eğitilebilir. Batch 16, AMP açık, başlık LR 1e-4, omurga LR 1e-5. Eğitim günlüğünde 12 epoch’un tamamı var. Epoch sürelerinin toplamı **13 dk 15 sn**, B1 dahil yaklaşık **16 dk 42 sn**. Tepe PyTorch CUDA tahsisi 381,6 MiB, rezervasyonu 476 MiB.

```powershell
$env:PYTHONPATH = "src"
python -m thyroidai.train_b --scenario b3 --seed 42 --batch-size 16 --b1-checkpoint runs/b1-42/best.pt --output runs/b3-42
```

| Epoch | Eğitim kaybı | Doğrulama kaybı | Eğitim Macro-F1 | Doğrulama Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,7139 | 0,6240 | 0,5915 | 0,5787 |
| 2 | 0,5948 | 0,5629 | 0,6595 | 0,6335 |
| 3 | 0,5140 | 0,5126 | 0,7166 | 0,6926 |
| 4 | 0,4987 | 0,4692 | 0,7277 | 0,7420 |
| 5 | 0,4533 | 0,4362 | 0,7576 | 0,7648 |
| 6 | 0,4178 | 0,4473 | 0,7752 | 0,7689 |
| 7 | 0,3873 | 0,4313 | 0,7932 | 0,7804 |
| 8 | 0,3692 | 0,4356 | 0,8061 | 0,7896 |
| 9 | 0,3469 | 0,4216 | 0,8219 | 0,7902 |
| 10 | 0,3309 | 0,4233 | 0,8331 | 0,7995 |
| 11 | 0,3114 | 0,4640 | 0,8316 | 0,8033 |
| 12 | 0,2959 | 0,4657 | 0,8468 | 0,8009 |

- **Seçilen epoch 11.** Doğrulama Macro-F1 **0,8033**, doğruluk **%84,38**, malign precision **%69,02**, malign duyarlılığı **%73,96** (372/503). Beklenen checkpoint `runs/b3-42/best.pt`. Ölçümler terminal çıktısına dayanıyor.
- En düşük doğrulama kaybı 9. epoch’ta 0,4216. Son iki epoch’ta doğrulama kaybı artarken eğitim kaybı düşmeye devam etti. Doğrulama Macro-F1 ise 11. epoch’ta zirveye ulaştı ve 12. epoch’ta 0,8009’a indi. Bu, son bölümde aşırı öğrenme belirtisi. Checkpoint seçimi protokoldeki Macro-F1’e göre yapıldı.
- **Grafik** `ThyroidAI_B3_Seed42_Egitim_Grafigi.png`. Eğitim ve doğrulama eğrileri terminal metriklerinden üretildi.

## 5. Seed 42 doğrulama karşılaştırması

| Senaryo | En iyi epoch | Macro-F1 | Doğruluk | Malign duyarlılığı |
| --- | ---: | ---: | ---: | ---: |
| B1 | 3 | 0,6415 | %69,44 | %58,85 |
| B2 | 6 | 0,7965 | %84,28 | %69,38 |
| B3 | 11 | **0,8033** | **%84,38** | **%73,96** |

Bu koşuda B3, B2’ye göre yaklaşık 0,0068 Macro-F1 ve 4,57 yüzde puan malign duyarlılığı kazandı. Doğruluk farkı yaklaşık 0,10 yüzde puan. Sonuçlar tek tohumun doğrulama verisine ait.

## 6. Seed 123 doğrulama karşılaştırması

| Senaryo | En iyi epoch | Macro-F1 | Doğruluk | Malign duyarlılığı |
| --- | ---: | ---: | ---: | ---: |
| B1 | 3 | 0,6069 | %64,15 | %65,41 |
| B2 | 1 | 0,7291 | %76,83 | %73,56 |
| B3 | 11 | **0,8089** | **%84,22** | **%80,52** |

Bu seed’de B3 üç ölçütte de en yüksek değeri aldı. B2’ye göre doğrulama Macro-F1 artışı **0,0798**, malign duyarlılığı artışı **6,96 yüzde puan**. B3, seed 42’de de Macro-F1’de öndeydi. Üç tohumun özeti için seed 2026 ölçümleri bekleniyor.

### B1 · Epoch ölçümleri

| Epoch | Eğitim kaybı | Doğrulama kaybı | Eğitim Macro-F1 | Doğrulama Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,6926 | 0,6266 | 0,5515 | 0,6003 |
| 2 | 0,6548 | 0,6325 | 0,5872 | 0,5466 |
| **3** | **0,6513** | **0,6232** | **0,5924** | **0,6069** |

- İlk komut sistem Python’u kullanırken PyTorch yüklemesi kesildi. CUDA kontrolü proje `.venv` yorumlayıcısıyla `True` döndü. B1 aynı yorumlayıcıyla yeniden başlatıldı ve üç epoch tamamlandı.
- RTX 3050, PyTorch `2.11.0+cu128`, batch 16, AMP açık. Önceki koşularla aynı hasta bazlı ayrım ve ImageNet1K V1 başlangıcı. Yalnız `fc` eğitildi (1.026 parametre, LR 1e-3).
- Epoch süreleri toplamı 273,53 sn (yaklaşık 4 dk 34 sn). Tepe PyTorch CUDA tahsisi 124,8 MiB ve rezervasyonu 146 MiB. Seçilen 3. epoch’ta malign precision %39,21. Çıktı dizini `runs/b1-123`, B2/B3 başlangıcı `runs/b1-123/best.pt`.

### B2 · Epoch ölçümleri

| Epoch | Eğitim kaybı | Doğrulama kaybı | Eğitim Macro-F1 | Doğrulama Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| **1** | **0,6443** | **0,5028** | **0,6373** | **0,7291** |
| 2 | 0,5208 | 0,4883 | 0,7090 | 0,7233 |
| 3 | 0,4440 | 0,4794 | 0,7583 | 0,7082 |
| 4 | 0,4308 | 0,5138 | 0,7670 | 0,6881 |
| 5 | 0,4002 | 0,4679 | 0,7829 | 0,7241 |

- B2, seed 123 B1 checkpoint’inden (`runs/b1-123/best.pt`) ve aynı hasta bazlı ayrımdan başladı. Batch 16, AMP açık, `layer4` ve `fc` eğitildi. Başlık LR 3e-4, omurga LR 1e-4.
- En yüksek doğrulama Macro-F1’i 1. epoch’ta **0,7291**. Aynı epoch’ta doğruluk %76,83, malign precision %54,49 ve malign duyarlılığı %73,56 (370/503). Sonraki dört epoch bu skoru geçemedi. Koşunun 5. epoch’ta bitmesi erken durdurma sabrı 4 ile uyumlu.
- Epoch süreleri toplamı **514,99 sn** (8 dk 35 sn). Tepe PyTorch CUDA tahsisi 220,3 MiB ve rezervasyonu 302 MiB. Çıktı dizini `runs/b2-123`, seçilen checkpoint `runs/b2-123/best.pt`.

### B3 · Epoch ölçümleri

| Epoch | Eğitim kaybı | Doğrulama kaybı | Eğitim Macro-F1 | Doğrulama Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,6858 | 0,5716 | 0,6027 | 0,6367 |
| 2 | 0,5841 | 0,5282 | 0,6675 | 0,6932 |
| 3 | 0,5065 | 0,4931 | 0,7218 | 0,7045 |
| 4 | 0,4842 | 0,4778 | 0,7368 | 0,7279 |
| 5 | 0,4459 | 0,4453 | 0,7598 | 0,7748 |
| 6 | 0,4115 | 0,4372 | 0,7799 | 0,7905 |
| 7 | 0,3910 | 0,4317 | 0,7880 | 0,7852 |
| 8 | 0,3640 | 0,4294 | 0,8079 | 0,7810 |
| 9 | 0,3344 | 0,4311 | 0,8296 | 0,7864 |
| 10 | 0,3190 | 0,4424 | 0,8309 | 0,8056 |
| **11** | **0,3059** | **0,4218** | **0,8425** | **0,8089** |
| 12 | 0,2900 | 0,4372 | 0,8519 | 0,8035 |

- B3, B2 ile aynı seed 123 B1 checkpoint’inden ve aynı hasta bazlı ayrımdan başladı. Komut çıktısında iki SHA-256 değeri de eşleşiyor. Batch 16, AMP açık, tüm 11.177.538 parametre eğitilebilir. Başlık LR 1e-4, omurga LR 1e-5.
- 12 epoch tamamlandı. Seçilen 11. epoch’ta doğrulama Macro-F1 %80,89, doğruluk %84,22, malign precision %66,61 ve malign duyarlılığı %80,52 (405/503). Çıktı dizini `runs/b3-123`, seçilen checkpoint `runs/b3-123/best.pt`.
- Epoch süreleri toplamı 912,59 sn (yaklaşık 15 dk 13 sn). Tepe PyTorch CUDA tahsisi 381,6 MiB, rezervasyonu 476 MiB.

## 7. Seed 2026 doğrulama karşılaştırması

| Senaryo | En iyi epoch | Macro-F1 | Doğruluk | Malign duyarlılığı |
| --- | ---: | ---: | ---: | ---: |
| B1 | 3 | 0,5942 | %61,06 | %77,73 |
| B2 | 4 | 0,7753 | %81,76 | %72,76 |
| B3 | 10 | **0,7993** | **%84,33** | %71,17 |

### B1 · Epoch ölçümleri

| Epoch | Eğitim kaybı | Doğrulama kaybı | Eğitim Macro-F1 | Doğrulama Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,6875 | 0,6382 | 0,5514 | 0,5550 |
| 2 | 0,6574 | 0,6235 | 0,5861 | 0,5921 |
| 3 | 0,6532 | 0,6154 | 0,5916 | 0,5942 |

- Üç epoch tamamlandı. En iyi doğrulama Macro-F1 ve seçilen checkpoint 3. epoch’a ait. Aynı epoch’ta malign precision %38,26, malign duyarlılığı 391/503. Çıktı dizini `runs/b1-2026`, B2/B3 başlangıcı `runs/b1-2026/best.pt`.
- RTX 3050 Laptop, PyTorch 2.11.0+cu128, batch 16, AMP açık. Önceki koşularla aynı manifest. `fc` için 1.026 eğitilebilir parametre ve LR 1e-3.
- Epoch süreleri toplamı 266,02 sn (4 dk 26 sn). Tepe PyTorch CUDA tahsisi 124,8 MiB, rezervasyonu 146 MiB.

### B2 · Epoch ölçümleri

| Epoch | Eğitim kaybı | Doğrulama kaybı | Eğitim Macro-F1 | Doğrulama Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,6612 | 0,5713 | 0,6305 | 0,5912 |
| 2 | 0,5230 | 0,4976 | 0,7079 | 0,7031 |
| 3 | 0,4601 | 0,4555 | 0,7485 | 0,7461 |
| **4** | **0,4323** | **0,4785** | **0,7632** | **0,7753** |
| 5 | 0,3989 | 0,4605 | 0,7840 | 0,7611 |
| 6 | 0,3788 | 0,4734 | 0,7969 | 0,7747 |
| 7 | 0,3438 | 0,4468 | 0,8188 | 0,7608 |
| 8 | 0,3269 | 0,5113 | 0,8231 | 0,7415 |

- B2, seed 2026 B1 checkpoint’inden (`runs/b1-2026/best.pt`) ve önceki koşularla aynı hasta ayrımından başladı. Batch 16, AMP açık. `layer4` ve `fc` eğitildi.
- En yüksek doğrulama Macro-F1 4. epoch’ta **0,7753**. Doğruluk **%81,76**, malign precision **%63,43**, malign duyarlılığı **%72,76** (366/503). Sonraki dört epoch bu skoru geçemedi. 8. epoch’ta bitmesi `patience=4` ile uyumlu.
- Epoch süreleri toplamı 602,87 sn (yaklaşık 10 dk 3 sn). Tepe PyTorch CUDA tahsisi 220,3 MiB ve rezervasyonu 302 MiB. Çıktı dizini `runs/b2-2026-retry`, seçilen checkpoint `runs/b2-2026-retry/best.pt`. [Seed 2026 eğrileri](figures/ThyroidAI_Seed2026_Egitim_Egrileri.svg) · [Doğrulama karşılaştırması](figures/ThyroidAI_Dogrulama_Karsilastirmasi.svg)

### B3 · Epoch ölçümleri

| Epoch | Eğitim kaybı | Doğrulama kaybı | Eğitim Macro-F1 | Doğrulama Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,7125 | 0,5831 | 0,5994 | 0,6410 |
| 2 | 0,6012 | 0,5607 | 0,6540 | 0,6720 |
| 3 | 0,5402 | 0,4995 | 0,7002 | 0,7015 |
| 4 | 0,5056 | 0,4881 | 0,7195 | 0,7384 |
| 5 | 0,4797 | 0,4672 | 0,7440 | 0,7664 |
| 6 | 0,4479 | 0,4589 | 0,7623 | 0,7761 |
| 7 | 0,4096 | 0,4401 | 0,7845 | 0,7826 |
| 8 | 0,3842 | 0,4349 | 0,7941 | 0,7713 |
| 9 | 0,3444 | 0,4503 | 0,8122 | 0,7990 |
| **10** | **0,3356** | **0,4695** | **0,8195** | **0,7993** |
| 11 | 0,3182 | 0,4696 | 0,8341 | 0,7989 |
| 12 | 0,2985 | 0,4319 | 0,8453 | 0,7887 |

- B3, seed 2026 B2 ile aynı B1 checkpoint’ini ve aynı hasta bazlı ayrımı kullandı. İki SHA-256 değeri logda eşleşti. Tüm 11.177.538 parametre eğitildi. Batch 16, AMP açık, başlık LR 1e-4 ve omurga LR 1e-5.
- 12 epoch tamamlandı. Seçilen 10. epoch’ta doğrulama Macro-F1 **0,7993**, doğruluk **%84,33**, malign precision **%69,92**, malign duyarlılığı **%71,17** (358/503). Çıktı dizini `runs/b3-2026`, seçilen checkpoint `runs/b3-2026/best.pt`.
- Epoch süreleri toplamı 1649,84 sn (27 dk 30 sn). B1 dahil yaklaşık 31 dk 56 sn. Tepe PyTorch CUDA tahsisi 381,6 MiB, rezervasyonu 476 MiB. [Seed 2026 eğrileri](figures/ThyroidAI_Seed2026_Egitim_Egrileri.svg)

## 8. Üç seed’in doğrulama özeti

| Model | Macro-F1 (ort. ± SS) | Doğruluk (ort. ± SS) | Malign duyarlılığı (ort. ± SS) |
| --- | ---: | ---: | ---: |
| B1 | 0,6142 ± 0,0245 | %64,88 ± 4,24 yp | %67,33 ± 9,59 yp |
| B2 | 0,7670 ± 0,0344 | %80,96 ± 3,79 yp | %71,90 ± 2,22 yp |
| B3 | 0,8038 ± 0,0048 | %84,31 ± 0,08 yp | %75,22 ± 4,80 yp |

B3, üç seed’in tamamında Macro-F1’de önde. B2’ye göre fark seed 42’de 0,0068, seed 123’te 0,0798, seed 2026’da 0,0240. Ortalama fark **0,0369 Macro-F1**. Seed 2026’da malign duyarlılığı B2’de %72,76, B3’te %71,17. B3’ün üç seed ortalamasında malign duyarlılığı daha yüksek. SS, örnek standart sapmasıdır (n=3). yp, yüzde puandır.

[Doğrulama karşılaştırması](figures/ThyroidAI_Dogrulama_Karsilastirmasi.svg)

## 9. Ortak test öncesi

17 Aralık 2026’da `python -m thyroidai.evaluate --verify-b` yerel Windows ortamında başarıyla tamamlandı. Dokuz koşunun checkpoint’i mimariye yüklendi ve seçilen epoch’lar, tamamlanma kayıtları, doğrulama geçmişi, geliştirme manifesti ve aynı seed’e ait B1 başlangıç bağlantıları eşleşti. Doğrulanan koşu listesi ve test adımları [ortak test kılavuzunda](ORTAK_TEST.md).

1. Model B’nin dokuz doğrulama koşusu tamamlandı. B3, ortalama doğrulama Macro-F1’e göre Model B ailesinin seçilen senaryosu. Her senaryonun üç seed’ine ait doğrulamada seçilen checkpoint’leri ve `completed.json` kayıtlarını yerelde sakla.
2. Baseline ve Model A’nın kodunu, ortak ayrım hash’ini ve seçilen yapılandırmalarını ekipçe doğrula. Sonuçları birleştirmeden önce ortak test okuyucusunu ve metrik sözleşmesini hazırla.
3. Ayarlar kilitlenince resmî testte her final checkpoint için tek çıkarım yap. Ortak tabloyu iki baseline, A, B1, B2 ve B3 için doldur. En iyi A ve doğrulamada seçilen B3 için karışıklık matrisi ve hata analizini aynı yerel test tahminlerinden çıkar. [Ortak deney ve teslim planı](https://github.com/yusa447/ThyroidAI/blob/main/docs/FET312_DENEY_VE_TESLIM_PLANI.md)
