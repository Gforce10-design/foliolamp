import json
from pathlib import Path
import unittest

from foliolamp import search

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample.json"


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.documents = json.loads(SAMPLE.read_text())["documents"]

    def test_requires_all_query_terms_and_returns_only_references(self):
        self.assertEqual(search(self.documents, {"orchard-1", "workshop-1"}, "blue orchard"),
                         [{"id": "orchard-1", "reference": "examples/sample.json#orchard-1"}])
        self.assertEqual(search(self.documents, {"orchard-1", "workshop-1"}, "blue workshop"), [])

    def test_private_and_unlisted_documents_are_skipped(self):
        self.assertEqual(search(self.documents, {"notes-1", "workshop-1"}, "blue orchard"), [])
        self.assertEqual(search(self.documents, set(), "blue orchard"), [])
