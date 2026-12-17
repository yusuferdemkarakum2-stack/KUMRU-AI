# Yusuf AI — sıfırdan model prototipi

Bu klasör, rastgele başlatılan küçük bir decoder-only Transformer içerir.
Kumru veya başka bir önceden eğitilmiş modelin ağırlıklarını kullanmaz.

## Eğitim hattı

Depo kök dizininde:

```bash
python -m pip install -r scratch/requirements.txt
python scratch/prepare_data.py
python scratch/train_tokenizer.py
python scratch/train.py
```

1. `prepare_data.py`: JSONL konuşmaları doğrular, boş ve yinelenen örnekleri
   ayıklar, eğitim/doğrulama metinlerini oluşturur.
2. `train_tokenizer.py`: yalnızca eğitim bölümüyle byte-level BPE tokenizer'ı
   sıfırdan eğitir ve `scratch/output/tokenizer.json` üretir.
3. `train.py`: rastgele başlatılmış YusufGPT ağırlıklarını eğitir ve
   `scratch/output/yusuf_gpt.pt` kontrol noktasını kaydeder.

Eğitim ayarları ortam değişkenleriyle değiştirilebilir:
`STEPS`, `BLOCK_SIZE`, `BATCH_SIZE`, `EVAL_INTERVAL`,
`LEARNING_RATE`.

## Şu anki durum ve sınırlar

- Veri hazırlama, tokenizer ve eğitim kodu hazırlandı; eğitim henüz çalıştırılmadı.
- Mevcut seed veri kümesi çok küçüktür. İlk eğitim yalnızca hattı test eder;
  genel amaçlı veya akıllı bir Türkçe asistan üretmez.
- Mimari 4 katmanlı, 128 boyutlu, kısa bağlamlı bir araştırma prototipidir.
- Gerçek model için çok daha büyük, kaliteli, izinli ve temiz veri ile ciddi
  hesaplama kaynağı gerekir. 6 GB RAM'li Android telefonda anlamlı sıfırdan
  LLM eğitimi gerçekçi değildir.
- Bu sürüm GGUF değildir ve Pocket AI ile doğrudan kullanılamaz.
- Veri kaynaklarının lisanslarını `SOURCES.md` içinde kaydedin. Kişisel veri,
  parola, API anahtarı veya özel mesaj eklemeyin.

## Davranış araştırması

Gereksiz retleri azaltma ve cevap tarzını değerlendirme çalışmaları yapılabilir.
Bu çalışma zararlı yazılım, kimlik bilgisi hırsızlığı, gizli gözetim, izinsiz
erişim veya güvenlik önlemlerini aşma faaliyetlerini kolaylaştıracak şekilde
eğitim vermeyi kapsamaz. "Abliteration" tek başına bilgi, doğruluk veya model
kalitesi kazandırmaz.
