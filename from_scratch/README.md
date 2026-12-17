# Yusuf AI — sıfırdan Transformer ve öğrenen bilgi hafızası

Bu klasör, hazır bir temel model kullanmadan geliştirilen deneysel Yusuf AI'nın ilk iskeletidir.

## Tasarım
- Model: rastgele ağırlıklarla başlayan decoder-only Transformer.
- Bilgi hafızası: kelime, anlam, kategori ve ilişkileri yerel JSON dosyasında saklar.
- Öğrenme akışı: kullanıcı yeni bir bilgi öğretir; sistem bunu kaydeder ve sonraki aramalarda kullanır.
- Kaynak/güven: her bilgi kaydında kaynak ve 0–1 arası güven değeri bulunur.
- Taşınabilirlik: bilgi hafızası ZIP olarak dışa/içe aktarılabilir.
- Hedefler: Termux ve ileride Kotlin Android uygulaması.

**Önemli ayrım:** Bilgi hafızasına yeni kelime eklemek, Transformer'ın sinir ağı ağırlıklarını yeniden eğitmek değildir. Hafıza yeni bilgiyi hemen saklayıp aratır; modelin gerçek ağırlıklarını eğitmek ayrı ve GPU/veri gerektiren bir işlemdir. Sistem her yeni bilgiyi otomatik olarak doğru kabul etmez; kaynak ve güven bilgisi tutar.

## Yusuf AI sohbet botu
Yerel sohbeti başlat:
```bash
python chat_cli.py
```
Eğitilmiş Transformer ağırlıkları hazırsa:
```bash
python chat_cli.py --model-dir runs/yusuf-ai
```
Sistem önce kayıtlı bilgi tabanında yanıt arar; bulamazsa yüklenmiş eğitilmiş Transformer'ı kullanır. Henüz eğitilmiş model yoksa bilmediğini açıkça söyler.

## Bilgi hafızasını kullanma
```bash
cd from_scratch
python knowledge_cli.py
```
Öğretme örneği: `öğret | elma | Bir meyve | biyoloji | meyve,bitki`
Sorma örneği: `anlam | elma`
Programı kapatıp açınca bilgiler knowledge.json dosyasında kalır.

## Python arayüzü
```python
from knowledge import KnowledgeBase
kb = KnowledgeBase('knowledge.json')
kb.teach('Ankara', "Türkiye'nin başkenti", category='coğrafya',
         relations=['Türkiye', 'başkent'], source='kullanıcı',
         confidence=0.9, consent=True)
print(kb.explain('ankara'))
print(kb.related('Ankara'))
kb.export_zip('YUSUF-BILGI.zip')
```
ZIP içe aktarma açık onay ister: `kb.import_zip('YUSUF-BILGI.zip', consent=True)`.
ZIP içeriğini paylaşmadan önce kontrol et; kişisel bilgiler içerebilir.

## Transformer eğitimi
GPU'lu bir Python ortamında:
```bash
pip install -r requirements.txt
python train.py --text training_corpus.txt --out runs/yusuf-ai
```
Eğitim metni kullanım/lisans koşulları uygun olmalı. İlk model küçük bir deneysel prototiptir; büyük sohbet modelleriyle aynı kalitede değildir. 6 GB RAM'li Android cihaz eğitim için değil, küçük model çıkarımı için hedeflenir.

## Model ZIP paketi
```bash
python package.py --run-dir runs/yusuf-ai --output YUSUF-AI.zip --knowledge knowledge.json
```
Şu anki ZIP paketleyici Transformer ağırlıkları içindir; Android ve Termux'ta doğrudan çalıştırılabilir ortak motor henüz tamamlanmadı. Android için uyumlu çıkarım biçimi ve çalışma motoru sonraki aşamadır.

## Testler
```bash
python -m unittest discover -v
```

## Dosyalar
- model.py: küçük decoder-only Transformer.
- train.py: tokenizer ve rastgele başlatılmış ağırlıklarla eğitim.
- memory.py: kullanıcı onaylı kişisel bellek.
- knowledge.py: kelime/anlam/ilişki bilgi tabanı ve ZIP yedeği.
- knowledge_cli.py: Türkçe komut satırı arayüzü.
- assistant.py ve chat_cli.py: bilgi tabanlı sohbet motoru ve Türkçe terminal arayüzü.
- runtime.py: eğitilmiş Transformer checkpoint yükleyicisi.
- test_knowledge.py ve test_assistant.py: otomatik testler.
- package.py: model ZIP paketleyici.