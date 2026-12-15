# ThyroidAI | FET312 Derin Öğrenme Final Projesi

**Soru:** B-mode tiroid ultrason görüntülerindeki nodüllerin benign (0) / malign (1) sınıflandırılmasında ImageNet ön eğitimli ResNet18, sıfırdan tasarlanmış CNN'e ve basit baseline'a göre nasıl bir performans sağlar?

Durum: Model B'nin pilot ve eğitim kodu model-b dalında hazır; gerçek veriyle ölçülmüş sonuç henüz yok. Akademik araştırma prototipi; klinik teşhis amacı taşımaz.

## Başlangıç
- `docs/EXPERIMENT_PROTOCOL.md`: yönerge, veri ve karşılaştırma protokolü
- `configs/experiment.yaml`: başlangıç hiperparametreleri (pilotla doğrulanacak)
- `docs/DATA_GOVERNANCE.md`: izin, gizlilik ve veri edinme
- `docs/WORKFLOW.md`, `AGENTS.md`, `GEMINI.md`: geliştirme ve bağımsız denetim

Dallar: main (ortak altyapı ve entegrasyon), baseline, model-a, model-b. Önce ortak altyapı main'de geliştirilecek ve bağımsız denetlenecek; sonra aynı main commit'i üç dala aktarılacak.

Kaynak: https://huggingface.co/datasets/VNPT-AI/ThyroidXL ; https://github.com/VNPT-AI-Official/ThyroidXL ; MICCAI 2025 DOI 10.1007/978-3-032-05182-0_60.
Veri ve ağırlıklar bu depoya eklenmez; erişim koşulları için resmi depoya başvurun. Kod, rapor ve toplu sonuçlar ayrı tutulur.


## Model B · Windows ve Colab

Model B kodu ve Colab not defteri `model-b` dalındadır. Depoyu bu dala alın, eşleşen CUDA destekli PyTorch ve torchvision kurulumunu yapın, ardından `python -m pip install -r requirements.txt` çalıştırın. Colab'da GPU çalışma zamanını seçin ve `notebooks/` altındaki Model B not defterinin yol hücresini doldurun.

Yetkili ThyroidXL kopyası `data/raw/ThyroidXL` altında veya `--data-root` ile verilen dizinde olabilir. Yalnızca eğitim verisini resmi kaynaktan indirmek için Hugging Face erişim koşullarını kabul edip `hf auth login` çalıştırın. Veri setinin commit SHA'sını kullanın:

```powershell
$env:PYTHONPATH = "src"
python -m thyroidai.download --revision VERI_SETI_COMMIT_SHA
python -m thyroidai.train_b --pilot --output runs/b1-pilot
```

Bash ortamında ilk satırın karşılığı `export PYTHONPATH=src`. Pilot B1'i iki epoch çalıştırır. Epoch süresi, CUDA tepe belleği ve doğrulama metrikleri `runs/` içine yazılır. Daha küçük batch pilotu için yeni çıktı diziniyle `--batch-size 8` kullanın. Çıktı dizinleri, ağırlıklar ve hasta kayıtları yereldir.

```text
python -m thyroidai.train_b --scenario b1 --seed 42 --output runs/b1-42
python -m thyroidai.train_b --scenario b2 --seed 42 --b1-checkpoint runs/b1-42/best.pt --output runs/b2-42
python -m thyroidai.train_b --scenario b3 --seed 42 --b1-checkpoint runs/b1-42/best.pt --output runs/b3-42
```

Tam Model B döngüsü notebook'ta üç tohumla çalıştırılabilir. B1 3 epoch, B2/B3 aynı B1 ağırlıklarından en çok 12 ek epoch alır. Resmî test kümesi pilot, eğitim ve doğrulama giriş noktalarına dahil edilmez. Final test tablosu, baseline ve Model A tamamlandıktan ve ayarlar kilitlendikten sonra hazırlanır. B1, B2 ve B3 ayarları `configs/experiment.yaml` dosyasındadır.
