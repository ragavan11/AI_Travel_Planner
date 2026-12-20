"""Run the actual retrieval and prompt code, with deterministic substitutes for external services."""
import unittest
from unittest.mock import Mock, patch
from src import config
from src.data_loader import load_all_documents
from src.rag_pipeline import TravelPlannerRAG, matching_locations


class DestinationTests(unittest.TestCase):
    def setUp(self):
        self.docs = load_all_documents(config.DATA_PATH)
        self.store = Mock(documents=self.docs)
        self.store.search.side_effect = lambda query, top_k: [
            {"document": d, "score": 0.8} for d in self.docs[:top_k]]
        self.embeddings = Mock()
        self.embeddings.encode.return_value = [[0.2]]
        with patch("src.rag_pipeline.LLMClient"):
            self.app = TravelPlannerRAG(self.embeddings, self.store)

    def test_unsupported_does_not_generate(self):
        for city in ["Reykjavik", "Go", "India", "", "Paris Texas"]:
            with self.assertRaisesRegex(ValueError, "No matching"):
                self.app.generate_itinerary(city, 2, "budget", [])
        self.app.llm.generate.assert_not_called()
        self.embeddings.encode.assert_not_called()

    def test_every_catalogue_destination(self):
        for city in {d["metadata"]["destination"] for d in self.docs}:
            docs = self.app.retrieve_context(city, [], 3, "budget")
            self.assertTrue(docs)
            self.assertLessEqual(len(docs), config.TOP_K_RETRIEVAL)
            self.assertEqual({d["document"]["metadata"]["destination"] for d in docs}, {city})

    def test_aliases(self):
        for name in ("Alleppey", " MUNNAR ", "Kerala", "Kerala, India"):
            self.assertEqual(matching_locations(name, self.docs), {"Munnar & Alleppey, Kerala, India"})

    def test_prompt_excludes_other_destinations(self):
        self.app.llm.generate.return_value = "Example"
        result = self.app.generate_itinerary(" tokyo ", 2, "budget", ["food"])
        self.assertEqual(result["itinerary"], "Example")
        prompt = self.app.llm.generate.call_args.args[1]
        self.assertIn("Tokyo, Japan", prompt)
        self.assertNotIn("Goa, India", prompt)


if __name__ == "__main__":
    unittest.main()
