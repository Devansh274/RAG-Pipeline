import json
import os
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from src.rag_pipeline.config import Settings


class SettingsTests(unittest.TestCase):
    def test_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings(_env_file=None)

        self.assertEqual(settings.max_documents, 10)
        self.assertEqual(settings.num_queries, 1)
        self.assertEqual(settings.chunking_scheme, "structure")
        self.assertEqual(settings.log_level, "INFO")
        self.assertEqual(settings.models[0].provider, "voyage")
        self.assertEqual(settings.models[0].name, "voyage-4-large")

    def test_environment_variables_override_defaults(self):
        with patch.dict(
            os.environ,
            {"MAX_DOCUMENTS": "25", "LOG_TO_FILE": "false"},
            clear=True,
        ):
            settings = Settings(_env_file=None)

        self.assertEqual(settings.max_documents, 25)
        self.assertFalse(settings.log_to_file)

    def test_api_keys_load_from_dotenv_and_are_masked(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text("VOYAGE_API_KEY=from-file\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                settings = Settings(_env_file=env_file)

        self.assertEqual(settings.get_api_key("voyage"), "from-file")
        self.assertNotIn("from-file", repr(settings))

    def test_environment_api_key_overrides_dotenv(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text("VOYAGE_API_KEY=from-file\n", encoding="utf-8")
            with patch.dict(os.environ, {"VOYAGE_API_KEY": "from-environment"}, clear=True):
                settings = Settings(_env_file=env_file)

        self.assertEqual(settings.get_api_key("voyage"), "from-environment")

    def test_models_keep_configured_order(self):
        models = [
            {"provider": "cohere", "name": "embed-v4.0"},
            {"provider": "local", "name": "BAAI/bge-large-en-v1.5"},
        ]
        with patch.dict(os.environ, {"MODELS": json.dumps(models)}, clear=True):
            settings = Settings(_env_file=None)

        self.assertEqual(
            [model.model_dump() for model in settings.models],
            models,
        )

    def test_module_does_not_export_legacy_constants(self):
        config_module = import_module("src.rag_pipeline.config")

        self.assertFalse(hasattr(config_module, "MAX_DOCUMENTS"))
        self.assertFalse(hasattr(config_module, "MODELS"))


if __name__ == "__main__":
    unittest.main()
