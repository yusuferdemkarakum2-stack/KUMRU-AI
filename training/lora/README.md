# Yusuf AI — Qwen2.5 tabanlı geliştirme

Aktif geliştirme yolu artık sıfırdan küçük Transformer eğitmek değil; Apache-2.0 lisanslı Qwen2.5-1.5B-Instruct üzerine QLoRA adaptörü eğitmektir.

## Klasörler

- training/lora/train.py: CUDA GPU üzerinde QLoRA eğitimi.
- training/lora/merge_adapter.py: LoRA adaptörünü temel modelle birleştirme.
- training/lora/export_gguf.sh: birleştirilmiş modeli GGUF F16 ve ardından Q4_K_M olarak dışa aktarma.
- training/seed.jsonl: küçük başlangıç veri dosyası; tek başına gerçek eğitim için yeterli değildir.
- scratch/: önceki sıfırdan Transformer prototipi; yeni ana eğitim yolu değildir.

## Önemli donanım notu

Huawei Android 10 ve 6 GB RAM hedefi, son quantize GGUF modelini çalıştırmayı denemek içindir. QLoRA eğitimi CUDA destekli NVIDIA GPU bulunan Linux ortamı gerektirir. Standart GitHub Actions runner'ı veya Android telefon gerçek model eğitimi için uygun değildir. Bu depoya henüz eğitilmiş adaptör ya da GGUF dosyası eklenmedi.

Ayrıntılı adımlar için training/lora/README.md dosyasına bakın.

## Güvenli veri ilkeleri

Yalnızca kullanım izni bulunan, kaliteli Türkçe eğitim örnekleri kullanın. Kişisel veri, parola, API anahtarı veya özel mesaj eklemeyin. Eğitim; programlama, matematik, Android hata ayıklama, APK inceleme ve savunma odaklı güvenlik konularıyla sınırlıdır. Keylogger/RAT/trojan geliştirme, kimlik bilgisi hırsızlığı, gizli gözetim veya izinsiz erişimi kolaylaştıran içerikler eklenmemelidir.
