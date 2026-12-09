import unittest
from importlib import import_module
from unittest.mock import Mock, patch

import app

main_module = import_module("src.rag_pipeline.main")


class AppEntryPointTests(unittest.TestCase):
    def test_app_main_delegates_to_application_main(self):
        with patch.object(app, "run_application", return_value=130) as run_application:
            result = app.main()

        self.assertEqual(result, 130)
        run_application.assert_called_once_with()


class MainStartupTests(unittest.TestCase):
    def test_main_configures_logging_validates_and_runs(self):
        calls = []

        def record_call():
            calls.append("called")

        with (
            patch.object(main_module, "setup_logging", return_value=None),
            patch.object(main_module, "validate_config", side_effect=record_call) as validate,
            patch.object(main_module, "run", side_effect=record_call) as run,
            patch.object(main_module, "logger", Mock()),
        ):
            result = main_module.main()

        self.assertEqual(result, 0)
        validate.assert_called_once_with()
        run.assert_called_once_with()
        self.assertEqual(calls, ["called", "called"])

    def test_main_returns_failure_when_startup_raises(self):
        with (
            patch.object(main_module, "setup_logging", return_value=None),
            patch.object(
                main_module,
                "validate_config",
                side_effect=ValueError("invalid config"),
            ),
            patch.object(main_module, "run") as run,
            patch.object(main_module, "logger", Mock()),
        ):
            result = main_module.main()

        self.assertEqual(result, 1)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
