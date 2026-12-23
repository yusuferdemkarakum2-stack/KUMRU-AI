# KUMRU-AI — Yusuf Edition

Türkçe odaklı, CPU üzerinde küçük bir dil modeli eğitme deneyi. Güncel ana model mimarisi **LlamaForCausalLM**'dir; eski özel karakter tabanlı Transformer mimarisi artık kullanılmaz.

## Yusuf AI — Llama / Pocket AI

- Hugging Face Transformers içinde standart `LlamaForCausalLM` mimarisi.
- SentencePiece BPE tokenizer; Türkçe karakterleri destekler.
- Eğitim CPU üzerinde, NVIDIA/CUDA gerektirmeden yapılır.
- llama.cpp ile GGUF'e dönüştürülür ve `Q4_K_M` olarak sıkıştırılır.
- Çıktı hedefi: Pocket AI gibi GGUF + llama.cpp tabanlı uygulamalarda içe aktarılabilen model.

## GitHub Actions ile eğit ve GGUF oluştur

1. Depoda **Actions** sekmesini aç.
2. **Train Yusuf AI Llama + Pocket AI GGUF (CPU)** workflow'unu seç.
3. İlk teknik deneme için 300 adım; daha uzun deneme için 3000 adım seç.
4. İşlem başarıyla bittiğinde **yusuf-ai-pocket-ai-gguf** artifact'ini indir.
5. Artifact içindeki `yusuf-ai-Q4_K_M.gguf` dosyasını Pocket AI içe aktarma bölümünden seç. Pocket AI sürümünde GGUF/Llama model desteği etkin olmalıdır.

Workflow önce Hugging Face Llama modelini eğitir, ardından llama.cpp'nin resmi `convert_hf_to_gguf.py` aracıyla GGUF'e çevirir, Q4_K_M quantization uygular ve `llama-cli` ile açılış testi yapar. Dönüşüm veya açılış testi başarısız olursa workflow başarısız sayılır; doğrulanmamış dosya başarılı artifact olarak sunulmaz.

## Model mimarisi ve sınırlar

Bu, büyük bir hazır sohbet modelinin kopyası değildir; ağırlıkları rastgele başlatılan küçük bir Llama modelidir. Mevcut Türkçe veri kümesi küçüktür. Bu nedenle modelin sohbet kalitesi sınırlı olabilir; 3000 adım tek başına yüksek kalite garantisi vermez. Kalite için daha büyük, çeşitli, temiz ve kullanım lisansı uygun Türkçe veri gerekir.

Eski `training/from_scratch/` dosya yolları geriye dönük komut uyumluluğu için tutulur; yeni eğitim ve üretim kodu `training/llama/` altındadır. Eski karakter tabanlı checkpoint'ler yeni Llama mimarisiyle uyumlu değildir ve otomatik olarak taşınmaz.

## Güvenli kullanım kapsamı

Savunma amaçlı analiz ve güvenli yazılım geliştirme desteklenir. Zararlı yazılım, kimlik bilgisi hırsızlığı, izinsiz erişim ve gizli izleme amaçlı özellikler proje kapsamı dışındadır.
