import tempfile
import unittest
from pathlib import Path
from knowledge import KnowledgeBase
from assistant import YusufAssistant


class AssistantTests(unittest.TestCase):
    def test_greeting(self):
        bot = YusufAssistant(KnowledgeBase(":memory:"))
        self.assertIn("Merhaba", bot.reply("Selam"))

    def test_answers_taught_definition(self):
        with tempfile.TemporaryDirectory() as folder:
            kb = KnowledgeBase(Path(folder) / "knowledge.json")
            kb.teach("Elma", "Bir meyve", category="biyoloji",
                     relations=["meyve"], consent=True)
            answer = YusufAssistant(kb).reply("Elma nedir?")
            self.assertIn("Bir meyve", answer)
            self.assertIn("meyve", answer)

    def test_unknown_is_honest(self):
        bot = YusufAssistant(KnowledgeBase(":memory:"))
        self.assertIn("henüz kayıtlı bilgim yok", bot.reply("Kuantum nedir?"))


if __name__ == "__main__":
    unittest.main()
