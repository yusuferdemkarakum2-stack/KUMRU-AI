# Yusuf AI — sıfırdan Transformer

Bu klasör, hazır bir temel model kullanmadan eğitilecek deneysel Yusuf AI Transformer'ının ilk geliştirme iskeletidir.

## Tasarım kararları
- Mimari: decoder-only Transformer (GPT tarzı).
- Başlangıç: rastgele ağırlıklar; Qwen/Llama veya başka hazır model ağırlığı yüklenmez.
- Bellek: kullanıcı onayıyla kaydedilen bilgiler, sohbet geçmişinden ayrı JSON kayıtlarıdır.
- Taşınabilirlik: model dosyaları + tokenizer + config + isteğe bağlı bellek yedeği tek ZIP paketine alınır.
- Hedef çalışma ortamları: Termux ve daha sonra Kotlin Android uygulaması. Aynı ZIP şeması kullanılacak; her ortam için uygun çalışma motoru gerekir.

## Önemli gerçekler
İlk sürüm bir araştırma/prototiptir; büyük bir sohbet modelinin kalitesinde değildir. Sıfırdan anlamlı bir dil modeli için çok daha büyük ve lisansı uygun Türkçe/çok dilli metin verisi, GPU eğitimi, değerlendirme ve güvenlik testleri gerekir. 6 GB RAM'li Android telefon eğitim için değil, küçük ve kuantize edilmiş model çıkarımı için hedeflenir.

## Dosyalar
- `model.py`: küçük decoder-only Transformer.
- `train.py`: tokenizer ve rastgele başlatılmış ağırlıklarla eğitim; GPU varsa kullanır.
- `memory.py`: açık kullanıcı onayıyla kişisel bilgi belleği ve JSON dışa/içe aktarma.
- `package.py`: model + tokenizer + config + isteğe bağlı bellek yedeğini ZIP'e koyar.

## Eğitim
GPU'lu bir Python ortamında:
```bash
pip install -r from_scratch/requirements.txt
python from_scratch/train.py --text training_corpus.txt --out runs/yusuf-ai
```
Eğitim metni kullanıcı tarafından sağlanmalı veya kullanım/lisans koşulları uygun kaynaklardan hazırlanmalıdır. Bu ilk iskelet, sohbet kalitesini garanti etmez.

## ZIP üretme
```bash
python from_scratch/package.py --run-dir runs/yusuf-ai --output YUSUF-AI.zip
```
Bellek yedeği yalnızca kullanıcı açıkça isterse eklenir:
```bash
python from_scratch/package.py --run-dir runs/yusuf-ai --output YUSUF-AI.zip --memory memory/knowledge.json
```

ZIP içine kişisel bellek eklemek hassas bilgiler içerebilir. Paylaşmadan önce içeriğini kontrol edin. Model paketi ile kişisel bellek yedeğini ayrı tutmak daha güvenlidir.
