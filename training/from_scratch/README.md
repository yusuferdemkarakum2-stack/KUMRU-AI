# Yusuf AI 10M — sıfırdan CPU eğitimi

Bu deney, hazır bir temel model indirmez. Ağırlıklar rastgele başlatılır ve Türkçe karakter dizileri üzerinde decoder-only Transformer eğitilir.

## Mimari
- 8 Transformer bloğu, 320 gizil boyut, 8 attention başlığı
- 4x feed-forward katmanı, ağırlık paylaşan karakter çıkış başlığı
- 256 karakter bağlamı (varsayılan)
- PyTorch CPU; CUDA ve NVIDIA gerektirmez

Parametre sayısı tokenizer sözlüğünün büyüklüğüne bağlı olarak yaklaşık 10 milyon olur; gerçek sayı eğitim günlüğünde yazdırılır.

## Veri
- `training/seed.jsonl`: sohbet örnekleri
- `training/corpus.txt`: ek Türkçe metin
Yalnızca kendi yazdığınız veya lisansı eğitim ve yeniden dağıtıma izin veren metinleri ekleyin. Kişisel mesaj, parola, API anahtarı veya özel bilgi eklemeyin.

## GitHub Actions
Actions → **Train Yusuf AI 10M (CPU)** → Run workflow. İlk deneme için 300 adım seçin. Çıktı, Actions run içindeki `yusuf-ai-10m-cpu` artifact'idir.

## Yerel çalıştırma
```bash
pip install -r training/from_scratch/requirements.txt
python training/from_scratch/train.py --steps 300
python training/from_scratch/chat.py --prompt "Naber?"
```

## Sınırlar
Bu küçük deneysel modeldir; genel amaçlı sohbet modeli kalitesinde değildir. Mevcut veri miktarı yalnızca hattı doğrulamak için yeterlidir. Anlamlı Türkçe üretim için çok daha büyük, çeşitli, temiz ve lisansı uygun bir Türkçe derlem gerekir. CPU eğitimi yavaştır. Eğitim çıktısı otomatik olarak Git deposuna eklenmez; artifact olarak saklanır.
