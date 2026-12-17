import tempfile
import unittest
from pathlib import Path
from knowledge import KnowledgeBase


class KnowledgeBaseTests(unittest.TestCase):
    def test_teach_and_case_insensitive_lookup(self):
        with tempfile.TemporaryDirectory() as folder:
            kb = KnowledgeBase(Path(folder) / "knowledge.json")
            kb.teach("Elma", "Bir meyve", category="biyoloji",
                     relations=["meyve"], consent=True)
            self.assertEqual(kb.explain("ELMA")["meaning"], "Bir meyve")

    def test_requires_consent(self):
        with tempfile.TemporaryDirectory() as folder:
            kb = KnowledgeBase(Path(folder) / "knowledge.json")
            with self.assertRaises(PermissionError):
                kb.teach("Ankara", "Türkiye'nin başkenti")

    def test_relation_and_search(self):
        with tempfile.TemporaryDirectory() as folder:
            kb = KnowledgeBase(Path(folder) / "knowledge.json")
            kb.teach("Python", "Bir programlama dili",
                     relations=["programlama"], consent=True)
            self.assertEqual(len(kb.related("Python")), 1)
            self.assertEqual(len(kb.search("programlama")), 1)

    def test_zip_export_import(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            kb = KnowledgeBase(path / "one.json")
            kb.teach("Ankara", "Türkiye'nin başkenti", consent=True)
            archive = kb.export_zip(path / "backup.zip")
            other = KnowledgeBase(path / "two.json")
            self.assertEqual(other.import_zip(archive, consent=True), 1)
            self.assertEqual(other.explain("ankara")["meaning"], "Türkiye'nin başkenti")


if __name__ == "__main__":
    unittest.main()
