# ThyroidAI · Model B deney günlüğü

16 Aralık 2026 · Dal: `model-b`

Bu günlük Windows üzerinde yürütülen Model B deneyinin kurulumunu, veri hazırlığını ve eğitim sonuçlarını kaydeder. Ölçümler yerel terminal çıktılarına dayanır. [Model B görev planı](BILINMESI_GEREKENLER.md)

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

## 4. Sıradaki koşular

1. Seed 42 için B3’ü, B2 ile aynı B1 başlangıcından çalıştır. Bu senaryoda ResNet-18’in tüm katmanları açılır.

   ```powershell
   $env:PYTHONPATH = "src"
   python -m thyroidai.train_b --scenario b3 --seed 42 --batch-size 16 --b1-checkpoint runs/b1-42/best.pt --output runs/b3-42
   ```

2. B3 bitince bu günlüğe en iyi doğrulama epoch’unu, Macro-F1, doğruluk, malign duyarlılığı, süre, tepe CUDA belleği ve eğrileri ekle.
3. Seed 123 ve 2026 için B1/B2/B3 zincirini tamamla. Her seed’de B2 ve B3 o seed’in aynı B1 checkpoint’inden başlar. Üç seed’in doğrulama sonuçlarını ortalama ± örnek standart sapma ile özetle.
4. Ekip yapılandırmaları kilitledikten sonra ortak resmî test ve A/B karşılaştırması yapılacak. Her yeni koşuda durum, komut, çıktı konumu ve seçilen checkpoint kaydedilecek.
