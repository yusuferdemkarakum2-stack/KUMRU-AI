"""Interactive Yusuf AI chat with optional trained model runtime."""
import argparse
from knowledge import KnowledgeBase
from assistant import YusufAssistant


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", help="Optional directory containing trained weights/config/tokenizer")
    args = parser.parse_args()
    kb = KnowledgeBase("knowledge.json")
    runtime = None
    if args.model_dir:
        from runtime import YusufRuntime
        runtime = YusufRuntime(args.model_dir)
        print("Eğitilmiş Transformer yüklendi.")
    bot = YusufAssistant(kb, language_model=runtime)
    print("Yusuf AI — yerel bilgi sohbeti")
    print("Komutlar: /q çıkış | /help yardım | öğret | kelime | anlam | kategori | ilişki1,ilişki2")
    while True:
        try:
            message = input("\nSen> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message in {"/q", "/quit", "/exit"}:
            break
        if message == "/help":
            print("Bilgi öğretme: öğret | elma | Bir meyve | biyoloji | meyve,bitki")
            print("Soru sorma: Elma nedir? veya elma")
            print("Bilgiler knowledge.json dosyasında saklanır.")
            continue
        if message.startswith("öğret |"):
            parts = [part.strip() for part in message.split("|")]
            if len(parts) < 3:
                print("Biçim: öğret | kelime | anlam | kategori | ilişkiler")
                continue
            category = parts[3] if len(parts) > 3 and parts[3] else "genel"
            relations = [x.strip() for x in parts[4].split(",") if x.strip()] if len(parts) > 4 else []
            try:
                item = kb.teach(parts[1], parts[2], category=category,
                                relations=relations, source="kullanıcı öğretimi",
                                confidence=0.8, consent=True)
                print(f"Yusuf AI> Öğrendim ve yerel bilgi hafızasına kaydettim: {item['term']}.")
            except (ValueError, PermissionError) as exc:
                print(f"Yusuf AI> Kaydedemedim: {exc}")
            continue
        print("Yusuf AI> " + bot.reply(message))


if __name__ == "__main__":
    main()
