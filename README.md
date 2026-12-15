# ThyroidAI | FET312 Derin Öğrenme Final Projesi

**Soru:** B-mode tiroid ultrason görüntülerindeki nodüllerin benign (0) / malign (1) sınıflandırılmasında ImageNet ön eğitimli ResNet18, sıfırdan tasarlanmış CNN'e ve basit baseline'a göre nasıl bir performans sağlar?

Durum: başlangıç protokolü; modeller henüz eğitilmedi, sonuç yok. Akademik araştırma prototipi; klinik teşhis amacı taşımaz.

## Başlangıç
- `docs/EXPERIMENT_PROTOCOL.md`: yönerge, veri ve karşılaştırma protokolü
- `configs/experiment.yaml`: başlangıç hiperparametreleri (pilotla doğrulanacak)
- `docs/DATA_GOVERNANCE.md`: izin, gizlilik ve veri edinme
- [Baseline dalının görevleri ve deney ayarları](docs/baseline/BILINMESI_GEREKENLER.md)
- [Ortak deney ve teslim planı](https://github.com/yusa447/ThyroidAI/blob/main/docs/FET312_DENEY_VE_TESLIM_PLANI.md)

Dallar: main (ortak altyapı ve entegrasyon), baseline, model-a, model-b. Önce ortak altyapı main'de geliştirilecek ve bağımsız denetlenecek; sonra aynı main commit'i üç dala aktarılacak.

Kaynak: https://huggingface.co/datasets/VNPT-AI/ThyroidXL ; https://github.com/VNPT-AI-Official/ThyroidXL ; MICCAI 2025 DOI 10.1007/978-3-032-05182-0_60.
Veri ve ağırlıklar bu depoya eklenmez; erişim koşulları için resmi depoya başvurun. Kod, rapor ve toplu sonuçlar ayrı tutulur.
