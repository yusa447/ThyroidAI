# ThyroidAI | FET312 Derin Öğrenme Final Projesi

**Araştırma sorusu:** Aynı hasta bazlı ThyroidXL [1], [2] bölümlerinde ImageNet [3] ön eğitimli ResNet-18’in [4], [5] B1, B2 ve B3 uyarlamaları, tiroid nodülü malignite sınıflandırmasında (`benign=0`, `malignant=1`) sıfırdan eğitilen özel CNN’e (Model A) ve basit temel modellere (çoğunluk sınıfı ve lojistik regresyon [6]) göre görüntü düzeyinde Macro-F1’i ne kadar değiştirir?

> Akademik model değerlendirmesidir; klinik tanı amacıyla kullanılamaz.

## Özet Resmî Test Sonuçları (2.094 görüntü · 739 hasta · n=3 tohum)

| Model / Senaryo | Eğitilebilir Parametre | Val Macro-F1 (ort. ± SS) | Test Macro-F1 (ort. ± SS) | Test Doğruluk | Test Malign Recall | Test ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Çoğunluk sınıfı | 0 | 0,4241 | 0,3485 | %53,49 | %0,00 | 0,5000 |
| Lojistik regresyon (`C=0,1`) | 1.025 | 0,6100 ± 0,0000 | 0,6689 | %67,14 | %62,83 | 0,7348 |
| Model A (`4 blok CNN`, `lr=1e-3`) | 389.410 | 0,6311 ± 0,0142 | 0,6374 ± 0,0503 | %65,36 ± 3,33 yp | %50,55 ± 14,84 yp | 0,7048 ± 0,0243 |
| Model B1 (`fc`) | 1.026 | 0,6142 ± 0,0245 | 0,6572 ± 0,0101 | %65,97 ± 1,15 yp | %67,32 ± 9,19 yp | 0,7203 ± 0,0019 |
| Model B2 (`layer4 + fc`) | 8.394.754 | 0,7670 ± 0,0344 | 0,7701 ± 0,0218 | %77,22 ± 2,28 yp | %72,86 ± 0,58 yp | 0,8571 ± 0,0217 |
| **Model B3 (tüm ağ)** | 11.177.538 | **0,8038 ± 0,0048** | **0,8136 ± 0,0123** | **%81,61 ± 1,13 yp** | **%75,50 ± 3,44 yp** | **0,9039 ± 0,0056** |

Ayrıntılı tablolar, hasta düzeyi toplulaştırma, hata analizi, veri sızıntısı ve ImageNet–ThyroidXL ön eğitim örtüşmeme kontrolü: [FINAL_TEST_VE_HATA_ANALIZI.md](docs/FINAL_TEST_VE_HATA_ANALIZI.md)

## Sunum, Not Defterleri, Yapılandırma ve Grafikler
- **Proje Raporu (PDF):** [YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_ProjectReport.pdf](docs/YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_ProjectReport.pdf)
- **Sunum Videosu (YouTube, 9:53 · Liste Dışı):** https://youtu.be/YdHzqZ-W1gM
- **Sunum Videosu (MP4, 27,85 MB):** [YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_Presentation.mp4](docs/YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_Presentation.mp4)
- **Sunum (PowerPoint):** [YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_Presentation.pptx](docs/YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_Presentation.pptx)
- **Baseline:** [Notebook 1](notebooks/YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_1.ipynb)
- **Model A (Sıfırdan Özel CNN):** [Notebook 2](notebooks/YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_2.ipynb)
- **Model B (ResNet-18 B1/B2/B3):** [Notebook 3](notebooks/YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_3.ipynb)
- **Yapılandırma ve veri izni:** [configs/experiment.yaml](configs/experiment.yaml) · [docs/DATA_GOVERNANCE.md](docs/DATA_GOVERNANCE.md)
- **Özet grafikler (`docs/figures/`):**
  - Resmî test: [Karşılaştırma](docs/figures/ThyroidAI_Final_Test_Karsilastirmasi.svg) · [Karışıklık matrisleri](docs/figures/ThyroidAI_Final_Karisiklik_Matrisleri.svg) · [Hata örtüşmesi](docs/figures/ThyroidAI_Final_Hata_Ortusmesi.svg)
  - Model A: [Arama karşılaştırması](docs/figures/ThyroidAI_ModelA_Arama_Karsilastirmasi.svg) · [Arama eğrileri](docs/figures/ThyroidAI_ModelA_Arama_Egitim_Egrileri.svg) · [3 seed eğrileri](docs/figures/ThyroidAI_ModelA_Final_3Seed_Egitim_Egrileri.svg)
  - Model B: [Doğrulama karşılaştırması](docs/figures/ThyroidAI_Dogrulama_Karsilastirmasi.svg) · [Seed 42](docs/figures/ThyroidAI_Seed42_Egitim_Egrileri.svg) · [Seed 123](docs/figures/ThyroidAI_Seed123_Egitim_Egrileri.svg) · [Seed 2026](docs/figures/ThyroidAI_Seed2026_Egitim_Egrileri.svg)

## Veri Erişimi (Ham Veri Depoda Tutulmaz)
ThyroidXL veri seti için **10 Aralık 2026** tarihinde veri seti yazarından İstanbul Topkapı Üniversitesi ticari olmayan akademik final projesi kapsamında yazılı kullanım izni alınmıştır. Yazarın açık izni ve Hugging Face izinli (*gated*) erişim koşulları gereği ham veri seti (~6,5 GB), hasta kimlikleri, anotasyonlar ve örnek bazlı tahminler bu depoya yüklenmez ve yeniden dağıtılmaz ([DATA_GOVERNANCE.md](docs/DATA_GOVERNANCE.md)); veriye erişmek isteyen herkes resmî Hugging Face sayfasına (`https://huggingface.co/datasets/VNPT-AI/ThyroidXL`) yönlendirilir. Yalnızca **tohum 42 eğitilmiş model ağırlıkları** (ham veri içermeksizin) web demosu için GitHub Release (`v1.0-weights`) üzerinde ticari olmayan akademik kullanım ve ThyroidXL atfıyla paylaşılmaktadır. Yeniden üretim için her yetkili kullanıcı kendi Hugging Face hesabıyla koşulları kabul edip `hf auth login` yaptıktan sonra sabit revizyonu (`b15fe293bd74f1a8a4f05bf88bcdf06a1934125f`) indirmelidir:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m thyroidai.download --revision b15fe293bd74f1a8a4f05bf88bcdf06a1934125f --split train
# Kilitli final test değerlendirmesi için aynı revizyondan test bölümü:
python -m thyroidai.download --revision b15fe293bd74f1a8a4f05bf88bcdf06a1934125f --split test
```

## Yeniden Üretim Komutları (Sabit Tohumlar: `42, 123, 2026`)
Ortak geliştirme manifest SHA-256: `21847fd926745861ea0e2b7c2124f95824137087ba8b59283bfc6059753a4456`

```powershell
$env:PYTHONPATH = "src"
# 1) Baseline (CPU)
python -m thyroidai.train_baseline --output runs/baseline-validation
# 2) Model A arama ve 3 seed final eğitimleri (CUDA GPU)
python -m thyroidai.train_a --trial a1 --seed 42 --batch-size 16 --output runs/a1-42
python -m thyroidai.train_a --trial a2 --seed 42 --batch-size 16 --output runs/a2-42
python -m thyroidai.train_a --trial a3 --depth 4 --seed 42 --batch-size 16 --output runs/a3-42
python -m thyroidai.train_a --trial final --depth 4 --lr 0.001 --seed 123 --batch-size 16 --output runs/final-123
python -m thyroidai.train_a --trial final --depth 4 --lr 0.001 --seed 2026 --batch-size 16 --output runs/final-2026
# 3) Model B (B1 -> B2/B3, tüm 3 tohum için 9 koşu)
# Seed 42
python -m thyroidai.train_b --scenario b1 --seed 42 --output runs/b1-42
python -m thyroidai.train_b --scenario b2 --seed 42 --b1-checkpoint runs/b1-42/best.pt --output runs/b2-42-retry
python -m thyroidai.train_b --scenario b3 --seed 42 --b1-checkpoint runs/b1-42/best.pt --output runs/b3-42
# Seed 123
python -m thyroidai.train_b --scenario b1 --seed 123 --output runs/b1-123
python -m thyroidai.train_b --scenario b2 --seed 123 --b1-checkpoint runs/b1-123/best.pt --output runs/b2-123
python -m thyroidai.train_b --scenario b3 --seed 123 --b1-checkpoint runs/b1-123/best.pt --output runs/b3-123
# Seed 2026
python -m thyroidai.train_b --scenario b1 --seed 2026 --output runs/b1-2026
python -m thyroidai.train_b --scenario b2 --seed 2026 --b1-checkpoint runs/b1-2026/best.pt --output runs/b2-2026-retry
python -m thyroidai.train_b --scenario b3 --seed 2026 --b1-checkpoint runs/b1-2026/best.pt --output runs/b3-2026
# 4) Kilitli orijinal checkpoint doğrulama ve tek seferlik resmî test değerlendirmesi
# Not: evaluate --verify-b ve error_analysis orijinal kilitli deney klasörlerini/epoch'larını doğrular.
# Yeni eğitimlerde üretilen metrikleri doğrudan runs/<kosu>/history.json ve completed.json dosyalarından okuyun.
python -m thyroidai.evaluate --verify-b
python -m thyroidai.infer_a --verify --run-42 runs/a2-42 --run-123 runs/final-123 --run-2026 runs/final-2026
python -m thyroidai.predict_baseline --final-test --training-run runs/baseline-validation --output runs/final-inputs/logistic.csv
python -m thyroidai.infer_a --predict-test --run-42 runs/a2-42 --run-123 runs/final-123 --run-2026 runs/final-2026 --output-dir runs/final-inputs
python -m thyroidai.evaluate --final-test --predictions-root runs/final-inputs --output runs/official-test
# 5) Anonim toplu hata analizi ve SVG grafik üretimi
python -m thyroidai.error_analysis
```

## Canlı Web Demosu (Tek Tıkla Kurulum ve Deneme)
`web_demo/` klasörü, eğitilmiş modelleri (Grad-CAM ısı haritası ve 6 model canlı karşılaştırmasıyla) veritabanı gerektirmeden yerel tarayıcıda (`http://127.0.0.1:8765`) çalıştırır. Ham ThyroidXL veri seti (~6,5 GB) yerel olarak kurulu olmasa da **Dosya Yükle** sekmesinden kendi görüntünüzle canlı tahmin alabilirsiniz ve **Resmî Test & Modeller** sekmesinden toplu sonuçları inceleyebilirsiniz.

| Komut | Görev |
| --- | --- |
| `web_demo\1_kurulum.bat` | `.venv` oluşturur, paketleri kurar ve **tohum 42** model ağırlıklarını GitHub Release (`v1.0-weights`) üzerinden indirip SHA-256 doğrular. |
| `web_demo\2_baslat.bat` | Yerel sunucuyu arka planda başlatır ve tarayıcıda `http://127.0.0.1:8765` adresini açar. |
| `web_demo\3_durum.bat` | `.venv`, model ağırlıkları, yerel veri seti ve sunucu durumunu gösterir. |
| `web_demo\4_durdur.bat` | Çalışan sunucuyu temiz şekilde durdurur ve port `8765`'i serbest bırakır. |

> Ağırlıklar (`v1.0-weights`), ThyroidXL yazarının **10 Aralık 2026** tarihli yazılı izni kapsamında **yalnızca ticari olmayan akademik kullanım** için, ThyroidXL eğitim atfıyla yayımlanmıştır; ham veri içermez.

## Geliştirme Dalları
- `main`: Birleşik kod, üç teslim notebook'u, final test sonuçları ve anonim özet grafikler.
- `baseline`, `model-a`, `model-b`: Adım adım geliştirme geçmişi.

## Kaynakça (IEEE)
[1] V. H. Duong vd., “ThyroidXL: Advancing Thyroid Nodule Diagnosis with an Expert-Labeled, Pathology-Validated Dataset,” in *Proc. MICCAI*, 2025, doi: `10.1007/978-3-032-05182-0_60`.  
[2] VNPT-AI, “ThyroidXL (Dataset),” Hugging Face, rev. `b15fe293bd74f1a8a4f05bf88bcdf06a1934125f`. Erişim: https://huggingface.co/datasets/VNPT-AI/ThyroidXL  
[3] O. Russakovsky vd., “ImageNet Large Scale Visual Recognition Challenge,” *Int. J. Comput. Vis.*, c. 115, s. 3, ss. 211–252, Ara. 2015, doi: `10.1007/s11263-015-0816-y`.  
[4] K. He, X. Zhang, S. Ren ve J. Sun, “Deep Residual Learning for Image Recognition,” in *Proc. IEEE CVPR*, 2016, ss. 770–778, doi: `10.1109/CVPR.2016.90`.  
[5] PyTorch Contributors, “ResNet18 — Torchvision Models (`ResNet18_Weights.IMAGENET1K_V1`),” Erişim: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html  
[6] F. Pedregosa vd., “Scikit-learn: Machine Learning in Python,” *J. Mach. Learn. Res.*, c. 12, ss. 2825–2830, 2011.
