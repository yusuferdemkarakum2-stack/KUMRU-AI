"""Knowledge-grounded conversational layer for Yusuf AI.

This is a small local prototype, not a trained general-purpose language model.
It answers from saved knowledge and clearly says when it does not know.
"""
from __future__ import annotations

import re
from knowledge import KnowledgeBase, normalize_term


class YusufAssistant:
    def __init__(self, knowledge: KnowledgeBase | None = None, language_model=None) -> None:
        self.knowledge = knowledge or KnowledgeBase()
        self.language_model = language_model

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {
            normalize_term(token)
            for token in re.findall(r"[\wçğıöşüÇĞİÖŞÜ]+", text)
            if len(token) > 1
        }

    def reply(self, message: str) -> str:
        question = message.strip()
        if not question:
            return "Bir mesaj yaz; birlikte inceleyelim."

        normalized = normalize_term(question).strip(" .!?")
        if normalized in {"merhaba", "selam", "hey", "iyi günler", "iyi akşamlar"}:
            return "Merhaba! Ben Yusuf AI. Bana bir kelime veya bilgi öğretebilir ya da kayıtlı bilgilerimi sorabilirsin."

        # Direct definition requests: "X nedir?" / "X ne demek?"
        term = re.sub(
            r"\s+(nedir|ne demek|anlamı ne|kimdir)\??$",
            "",
            question,
            flags=re.IGNORECASE,
        ).strip(" ?.!:")
        direct = self.knowledge.explain(term)
        if direct:
            return self._format_entry(direct)

        # Rank known terms by overlap with the question.
        words = self._tokens(question)
        ranked: list[tuple[int, dict]] = []
        for key, item in self.knowledge.data["entries"].items():
            term_words = self._tokens(item.get("term", key))
            meaning_words = self._tokens(item.get("meaning", ""))
            relation_words = self._tokens(" ".join(item.get("relations", [])))
            score = 4 * len(words & term_words) + 2 * len(words & meaning_words) + len(words & relation_words)
            if score:
                ranked.append((score, item))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        if ranked and (ranked[0][0] >= 4):
            best_score = ranked[0][0]
            best = [item for score, item in ranked if score == best_score][:3]
            if len(best) == 1:
                return self._format_entry(best[0])
            return "Şunlarla ilgili kayıtlar buldum:\n" + "\n".join(
                f"- {item['term']}: {item['meaning']}" for item in best
            )

        if self.language_model is not None:
            generated = self.language_model.generate(question)
            if generated:
                return generated
        return (
            "Bu konuda henüz kayıtlı bilgim yok. Bana güvenilir bir açıklama "
            "öğretebilirsin: öğret | kelime | anlam | kategori | ilişkiler. "
            "Eğitilmiş bir model klasörü yüklenirse serbest metin üretimi de açılır."
        )

    @staticmethod
    def _format_entry(item: dict) -> str:
        answer = f"{item['term']}: {item['meaning']}"
        relations = item.get("relations") or []
        if relations:
            answer += "\nİlişkiler: " + ", ".join(relations)
        answer += f"\nKategori: {item.get('category', 'genel')}"
        answer += f" | Kaynak: {item.get('source', 'belirtilmedi')}"
        answer += f" | Güven: {float(item.get('confidence', 0.0)):.0%}"
        return answer
