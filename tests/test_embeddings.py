import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.rag_pipeline import embeddings


class EmbeddingApiKeyTests(unittest.TestCase):
    def test_voyage_client_uses_settings_key_instead_of_environment(self):
        client = object()
        client_factory = Mock(return_value=client)
        fake_voyage = SimpleNamespace(Client=client_factory)
        fake_settings = Mock()
        fake_settings.get_api_key.return_value = "from-settings"

        with (
            patch.object(embeddings, "_voyage_client", None),
            patch.object(embeddings, "settings", fake_settings),
            patch.dict(sys.modules, {"voyageai": fake_voyage}),
            patch.dict(os.environ, {"VOYAGE_API_KEY": "from-environment"}),
        ):
            result = embeddings._get_voyage_client()

        self.assertIs(result, client)
        fake_settings.get_api_key.assert_called_once_with("voyage")
        client_factory.assert_called_once_with(api_key="from-settings")

    def test_environment_key_alone_does_not_bypass_settings(self):
        client_factory = Mock()
        fake_voyage = SimpleNamespace(Client=client_factory)
        fake_settings = Mock()
        fake_settings.get_api_key.return_value = None

        with (
            patch.object(embeddings, "_voyage_client", None),
            patch.object(embeddings, "settings", fake_settings),
            patch.dict(sys.modules, {"voyageai": fake_voyage}),
            patch.dict(os.environ, {"VOYAGE_API_KEY": "from-environment"}),
        ):
            with self.assertRaisesRegex(RuntimeError, "VOYAGE_API_KEY"):
                embeddings._get_voyage_client()

        client_factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
