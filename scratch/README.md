# Yusuf AI — eski sıfırdan model prototipi

Bu klasör, ilk deneme olarak yazılmış küçük ve rastgele başlatılan decoder-only Transformer kodunu içerir. Bu artık ana geliştirme yolu değildir.

## Güncel yol

Yusuf AI için temel model Qwen2.5-1.5B-Instruct olarak seçildi. QLoRA eğitim, adaptörü birleştirme ve GGUF Q4_K_M dışa aktarma adımları training/lora/README.md dosyasındadır.

## Prototip durumu

- Bu klasördeki eğitim kodu gerçek bir genel amaçlı asistan üretmez.
- Mevcut seed veri kümesi çok küçüktür.
- Bu prototip GGUF değildir ve Pocket AI ile doğrudan kullanılamaz.
- 6 GB Android telefon hedefi eğitim değil, quantize edilmiş son modeli çalıştırmayı denemektir.
