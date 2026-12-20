"""Exercise startup without Streamlit, FAISS, model downloads or provider calls."""
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import MagicMock, patch

from dotenv import dotenv_values

from src import config
from src.data_loader import load_all_documents

ROOT = Path(__file__).resolve().parent


class Stopped(Exception):
    """Stand in for st.stop() during a script run."""


class SetupTests(unittest.TestCase):
    def test_template_matches_defaults_and_has_empty_keys(self):
        template = dotenv_values(ROOT / ".env.example")
        with patch.dict(os.environ, {}, clear=True), patch("dotenv.load_dotenv"):
            defaults = runpy.run_path(str(ROOT / "src" / "config.py"))
        names = {k for k, v in defaults.items() if k.isupper() and isinstance(v, (str, int, float))}
        self.assertEqual(set(template), names)
        for key in names:
            self.assertEqual(template[key], str(defaults[key]))
        for name in ("GOOGLE_API_KEY", "OPENAI_API_KEY"):
            self.assertEqual(template[name], "")

    def setUp(self):
        self.ui = MagicMock()
        self.ui.cache_resource.side_effect = lambda **kwargs: lambda func: func
        self.ui.stop.side_effect = Stopped
        self.ui.text_input.return_value = "Goa"
        self.ui.button.return_value = False
        self.vector_store = MagicMock()
        self.embedding = MagicMock()
        self.modules = {"streamlit": self.ui, "src.vector_store": self.vector_store,
                        "src.embeddings": self.embedding, "src.rag_pipeline": MagicMock()}

    def launch(self):
        with patch.dict(sys.modules, self.modules):
            return runpy.run_path(str(ROOT / "app.py"))

    def test_missing_key_stops_before_model_download(self):
        self.ui.button.return_value = True
        for provider, key in (("gemini", "GOOGLE_API_KEY"), ("openai", "OPENAI_API_KEY")):
            with self.subTest(provider=provider), patch.multiple(
                config, LLM_PROVIDER=provider, **{key: ""}
            ):
                with self.assertRaises(Stopped):
                    self.launch()
                self.assertIn(key, self.ui.error.call_args.args[0])
        self.embedding.EmbeddingModel.assert_not_called()

    def test_build_then_reuse_index(self):
        get_store = self.launch()["get_vector_store"]
        store = self.vector_store.FaissVectorStore
        store.exists.side_effect = [False, True]
        embedder = MagicMock(dimension=384)
        docs = load_all_documents(config.DATA_PATH)
        self.assertTrue(docs)
        self.assertIs(get_store(embedder), store.return_value)
        embedder.encode.assert_called_once_with([d["text"] for d in docs])
        store.return_value.add.assert_called_once_with(embedder.encode.return_value, docs)
        store.return_value.save.assert_called_once_with(str(config.INDEX_DIR))
        self.assertIs(get_store(embedder), store.load.return_value)
        store.load.assert_called_once_with(str(config.INDEX_DIR))
        self.assertEqual(embedder.encode.call_count, 1)


if __name__ == "__main__":
    unittest.main()
