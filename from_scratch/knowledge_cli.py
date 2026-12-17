"""Interactive Turkish CLI for teaching and querying Yusuf AI knowledge."""
import argparse
from knowledge import KnowledgeBase


def main() -> None:
    parser = argparse.ArgumentParser(description="Yusuf AI bilgi hafızası")
    parser.add_argument("--db", default="knowledge.json")
    args = parser.parse_args()
    kb = KnowledgeBase(args.db)
    print("Yusuf AI Bilgi Hafızası — çıkmak için /q")
    print("Öğret: öğret | kelime | anlam | kategori | ilişkili1,ilişkili2")
    while True:
        try:
            line = input("\nSen> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line == "/q":
            break
        if line.startswith("öğret |"):
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 3:
                print("Kullanım: öğret | kelime | anlam | kategori | ilişkili1,ilişkili2")
                continue
            relations = [x.strip() for x in parts[4].split(",")] if len(parts) > 4 and parts[4] else []
            category = parts[3] if len(parts) > 3 and parts[3] else "genel"
            try:
                item = kb.teach(parts[1], parts[2], category=category,
                                relations=relations, consent=True)
                print(f"Kaydedildi: {item['term']} → {item['meaning']}")
            except ValueError as exc:
                print(f"Hata: {exc}")
            continue
        if line.startswith("anlam |"):
            term = line.split("|", 1)[1].strip()
            item = kb.explain(term)
            if item:
                print(f"{item['term']}: {item['meaning']} [{item['category']}]")
                if item["relations"]:
                    print("İlişkiler:", ", ".join(item["relations"]))
                print(f"Kaynak: {item['source']} | Güven: {item['confidence']:.0%}")
            else:
                print("Bu kelime henüz bilgi hafızasında yok.")
            continue
        results = kb.search(line)
        if results:
            for item in results:
                print(f"- {item['term']}: {item['meaning']}")
        else:
            print("Henüz eşleşme yok. Öğretmek için 'öğret | ...' kullan.")


if __name__ == "__main__":
    main()
