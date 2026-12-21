# ThyroidAI | FET312 Derin Öğrenme Final Projesi

**Soru:** B-mode tiroid ultrason görüntülerindeki nodüllerin benign (0) / malign (1) sınıflandırılmasında ImageNet ön eğitimli ResNet18, sıfırdan tasarlanmış CNN'e ve basit baseline'a göre nasıl bir performans sağlar?

**Durum (Model A).** Pilot, manuel ayar araması (A1/A2/A3, seed `42`) ve seçilen 4 bloklu özel CNN (`32→64→128→256`, `lr=1e-3`, 389.410 eğitilebilir parametre) için üç seed (`42`, `123`, `2026`) doğrulama eğitimleri tamamlandı; üç final checkpoint ortak manifest (`21847fd9...`) üzerinde yerelde doğrulandı. Resmî test kümesi ekip ayarları kilitleyene kadar kapalı tutulur.

| Aşama / Koşu | Mimari · LR | Doğrulama Macro-F1 |
| --- | --- | ---: |
| A1 (seed 42) | 3 blok (`32→64→128`) · `1e-3` | 0,5828 |
| A2 (seed 42, seçilen) | 4 blok (`32→64→128→256`) · `1e-3` | **0,6186** |
| A3 (seed 42) | 4 blok (`32→64→128→256`) · `3e-4` | 0,6028 |
| **Final Model A (3 seed, ort. ± örnek SS)** | **4 blok (`32→64→128→256`) · `1e-3`** | **0,6311 ± 0,0142** |

[Model A deney günlüğü](docs/model-a/DENEY_GUNLUGU.md) · [Arama karşılaştırması](docs/model-a/figures/ThyroidAI_ModelA_Arama_Karsilastirmasi.svg) · [Final 3 seed eğrileri](docs/model-a/figures/ThyroidAI_ModelA_Final_3Seed_Egitim_Egrileri.svg)

## Başlangıç
- `docs/EXPERIMENT_PROTOCOL.md`: yönerge, veri ve karşılaştırma protokolü
- `configs/experiment.yaml`: deney yapılandırması
- `docs/DATA_GOVERNANCE.md`: izin, gizlilik ve veri edinme
- [Model A dalının görevleri ve deney ayarları](docs/model-a/BILINMESI_GEREKENLER.md)
- [Model A deney ve uygulama günlüğü](docs/model-a/DENEY_GUNLUGU.md)
- [Ortak deney ve teslim planı](https://github.com/yusa447/ThyroidAI/blob/main/docs/FET312_DENEY_VE_TESLIM_PLANI.md)

## Model A · Windows ve Colab

Model A kodu ve teslim not defteri `model-a` dalındadır. Depoyu bu dala alın, CUDA destekli PyTorch ve torchvision kurulumunu yapın, ardından `python -m pip install -r requirements.txt` çalıştırın. Yetkili ThyroidXL kopyası `data/raw/ThyroidXL` altında veya `--data-root` ile verilen dizinde olmalıdır.

```powershell
$env:PYTHONPATH = "src"
python -m thyroidai.train_a --summary-only
python -m thyroidai.train_a --trial a2 --seed 42 --batch-size 16 --pilot --output runs/a2-pilot-42
python -m thyroidai.train_a --trial a1 --seed 42 --batch-size 16 --output runs/a1-42
python -m thyroidai.train_a --trial a2 --seed 42 --batch-size 16 --output runs/a2-42
python -m thyroidai.train_a --trial a3 --depth 4 --seed 42 --batch-size 16 --output runs/a3-42
python -m thyroidai.train_a --trial final --depth 4 --lr 0.001 --seed 123 --batch-size 16 --output runs/final-123
python -m thyroidai.train_a --trial final --depth 4 --lr 0.001 --seed 2026 --batch-size 16 --output runs/final-2026
python -m thyroidai.infer_a --verify --run-42 runs/a2-42 --run-123 runs/final-123 --run-2026 runs/final-2026
```

Kaynak: https://huggingface.co/datasets/VNPT-AI/ThyroidXL ; https://github.com/VNPT-AI-Official/ThyroidXL ; MICCAI 2025 DOI 10.1007/978-3-032-05182-0_60.
Veri ve ağırlıklar bu depoya eklenmez; erişim koşulları için resmi depoya başvurun. Kod, rapor ve toplu sonuçlar ayrı tutulur.
