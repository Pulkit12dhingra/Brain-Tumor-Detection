import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import App


class ModelPathTests(unittest.TestCase):
    def test_default_path_is_repository_relative(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(App.resolve_model_path(), (App.APP_DIR / "final_model").resolve())

    def test_environment_override_accepts_absolute_path(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {App.MODEL_PATH_ENV: directory}):
                self.assertEqual(App.resolve_model_path(), Path(directory).resolve())

    def test_relative_override_is_resolved_from_app_directory(self):
        with patch.dict(os.environ, {App.MODEL_PATH_ENV: "artifacts/model"}):
            self.assertEqual(
                App.resolve_model_path(),
                (App.APP_DIR / "artifacts/model").resolve(),
            )

    def test_missing_artifacts_raise_actionable_error(self):
        missing = App.APP_DIR / "does-not-exist-model"
        with self.assertRaisesRegex(FileNotFoundError, App.MODEL_PATH_ENV):
            App.load_classifier_model(missing, loader=lambda path: object())

    def test_existing_path_is_passed_to_injected_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            received = []
            model = object()
            loaded = App.load_classifier_model(directory, loader=lambda path: received.append(path) or model)
            self.assertIs(loaded, model)
            self.assertEqual(received, [str(Path(directory).resolve())])


if __name__ == "__main__":
    unittest.main()
