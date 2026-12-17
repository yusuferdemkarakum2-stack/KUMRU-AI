# Yusuf AI — sıfırdan model prototipi

Bu klasör, rastgele başlatılan küçük bir decoder-only Transformer içerir.
Kumru veya başka bir önceden eğitilmiş modelin ağırlıklarını kullanmaz.

## Eğitim öncesi hazırlık

Depo kök dizininde:

```bash
python -m pip install torch
python scratch/prepare_data.py
python scratch/train.py
```

İlk komut JSONL konuşmalarını doğrular, boş/tekrarlı örnekleri ayıklar ve
`scratch/data/train.txt` ile `scratch/data/val.txt` dosyalarını üretir.
İkinci komut küçük prototipi rastgele ağırlıklardan eğitir ve
`scratch/output/yusuf_gpt.pt` kontrol noktasını kaydeder.

Eğitim ayarları ortam değişkenleriyle değiştirilebilir:
`STEPS`, `BLOCK_SIZE`, `BATCH_SIZE`, `EVAL_INTERVAL`,
`LEARNING_RATE`.

## Şu anki durum ve sınırlar

- Eğitim hattı hazırlandı; eğitim henüz çalıştırılmadı.
- Mevcut seed veri kümesi çok küçüktür. İlk eğitim yalnızca kodun çalıştığını
  kontrol eder; akıllı veya genel amaçlı Türkçe asistan üretmez.
- Model karakter tabanlı tokenizer ve 128 tokenlık kısa bağlam kullanan
  deneysel bir prototiptir.
- Gerçek model için çok daha büyük, kaliteli, izinli ve temiz bir veri kümesi
  ile ciddi hesaplama kaynağı gerekir. 6 GB RAM'li Android telefonda anlamlı
  sıfırdan LLM eğitimi gerçekçi değildir.
- Bu sürüm GGUF değildir ve Pocket AI ile doğrudan kullanılamaz.
- Kaynakların lisanslarını `SOURCES.md` içinde kaydedin; kişisel veya gizli
  verileri veri kümesine koymayın.

## Davranış araştırması

Gereksiz retleri azaltma ve cevap tarzını değerlendirme çalışmaları yapılabilir.
Bu çalışma zararlı yazılım, kimlik bilgisi hırsızlığı, gizli gözetim, izinsiz
erişim veya güvenlik önlemlerini aşma faaliyetlerini kolaylaştıracak şekilde
eğitim vermeyi kapsamaz. "Abliteration" tek başına bilgi, doğruluk veya model
kalitesi kazandırmaz.
