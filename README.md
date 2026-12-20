# KUMRU-AI — Yusuf Edition

Türkçe odaklı, CPU üzerinde sıfırdan küçük dil modeli eğitme deneyi.

## Yusuf AI 10M (from scratch)
- Hazır bir temel model kullanmadan rastgele ağırlıklarla başlar.
- Yaklaşık 10 milyon parametreli, karakter tabanlı decoder-only Transformer.
- PyTorch CPU ile çalışır; NVIDIA GPU veya CUDA gerekmez.
- Türkçe eğitim verisi: `training/seed.jsonl` ve `training/corpus.txt`.
- Eğitim kodu: `training/from_scratch/`.

## GitHub Actions ile eğit
1. Depoda **Actions** sekmesini aç.
2. **Train Yusuf AI 10M (CPU)** workflow'unu seç.
3. **Run workflow** düğmesine bas; ilk deneme için 300 adım bırak.
4. İşlem bitince run sayfasındaki **yusuf-ai-10m-cpu** artifact'ini indir.

Eğitilmiş ağırlıklar otomatik olarak Git'e commit edilmez; Actions artifact'inde 30 gün tutulur.

## Modeli deneme
Artifact içindeki `yusuf_ai.pt` dosyasını `training/output/yusuf-ai-10m/` klasörüne koyduktan sonra:
```bash
python training/from_scratch/chat.py --prompt "Naber?"
```

## Veri ve kalite notu
Mevcut örnekler yalnızca eğitim hattını başlatmak için küçük bir başlangıç kümesidir. Bu model, büyük bir sohbet modelinin kalitesinde değildir ve ilk eğitimden sonra anlamsız veya tekrarlı metin üretebilir. Daha iyi Türkçe için çok daha büyük, çeşitli, temiz ve lisansı eğitim kullanımına izin veren bir derlem gerekir. Kişisel mesaj, parola, API anahtarı veya özel bilgi eklemeyin.

## Önceki LoRA deneyi
`training/lora/` altındaki QLoRA kodu ayrı bir eski denemedir ve CUDA destekli GPU ister. NVIDIA'sız yeni yöntem `training/from_scratch/` altındadır.

## Güvenli kullanım kapsamı
Savunma amaçlı analiz ve güvenli yazılım geliştirme desteklenir. Zararlı yazılım, kimlik bilgisi hırsızlığı, izinsiz erişim ve gizli izleme amaçlı veri veya özellikler proje kapsamı dışındadır.
