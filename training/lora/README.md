# Yusuf AI — Qwen2.5 tabanlı geliştirme

Aktif yol, Apache-2.0 lisanslı `Qwen/Qwen2.5-1.5B-Instruct` üzerine QLoRA adaptörü eğitmek, adaptörü temel modele birleştirmek ve GGUF dışa aktarmaktır.

## Dosyalar

- `training/seed.jsonl`: Türkçe başlangıç eğitim verisi (son kontrol: 98 örnek).
- `training/lora/validate_dataset.py`: JSONL veri doğrulaması.
- `training/lora/train.py`: CUDA GPU üzerinde QLoRA eğitimi.
- `training/lora/merge_adapter.py`: LoRA adaptörünü temel modele birleştirme.
- `training/lora/export_gguf.sh`: F16 GGUF üretir, ardından `Q4_K_M` quantization uygular.
- `notebooks/yusuf_ai_train_merge_gguf_colab.ipynb`: Colab'da eğitimden GGUF indirmeye kadar adım adım defter.

## Colab ile çalıştırma

1. GitHub'daki `notebooks/yusuf_ai_train_merge_gguf_colab.ipynb` dosyasını açıp Google Colab'a aktar.
2. Colab'da **Runtime → Change runtime type → T4 GPU** seç.
3. Hücreleri sırayla çalıştır. İlk hücre `nvidia-smi` ile GPU'yu kontrol eder.
4. Eğitim bittikten sonra adaptör birleştirilir ve `yusuf-ai-Q4_K_M.gguf` oluşturulur.
5. Son hücre GGUF dosyasını indirir.

Eğitim için CUDA destekli NVIDIA GPU gerekir. Android telefon ve standart GitHub Actions runner'ı QLoRA eğitimini gerçekleştiremez. Bu nedenle depoya henüz eğitilmiş adaptör veya GGUF eklenmiş değildir. Colab oturumu kapanmadan çıktı dosyasını indir.

## Model boyutu ve cihaz

`Q4_K_M` seçimi 1.5B modelin bellekte daha az yer kaplamasını hedefler; gerçek RAM ihtiyacı bağlama uzunluğuna ve çalışma ayarlarına göre değişir. Huawei Android 10 / 6 GB RAM hedef cihazında çalıştırma testi ayrıca yapılmalıdır. GGUF üretmek, uygulamaya otomatik entegrasyon veya cihazda kesin çalışacağı anlamına gelmez.

## Veri kalitesi

98 örnek yalnızca başlangıç setidir; tek başına güçlü veya kapsamlı bir asistan için yeterli değildir. Bu eğitim bir denemedir, kalite garantisi değildir. Daha büyük, çeşitli, doğrulanmış ve kullanım izni bulunan Türkçe örnekler eklenmeli; ayrı bir değerlendirme setiyle test edilmelidir. Kişisel veri, parola, API anahtarı veya özel mesaj ekleme.

Eğitim içeriği güvenli programlama, matematik, Android hata ayıklama, APK inceleme ve savunma odaklı güvenlik konularına yöneliktir. Keylogger/RAT/trojan geliştirme, kimlik bilgisi hırsızlığı, gizli gözetim veya izinsiz erişimi kolaylaştıran içerikler eklenmemelidir.
