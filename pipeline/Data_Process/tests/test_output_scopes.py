"""Protected destinations need exact authority and safe multi-step recovery."""
from pathlib import Path
import tempfile
import unittest
from Data_Process.common.storage import (validate_output_path, output_scope,
    mark_artifact_root, ensure_new_output)


class OutputScopes(unittest.TestCase):
    def test_explicit_artifact_receipt_resumes_without_authorizing_siblings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root/'1_Data/new_artifacts'
            with output_scope(root, [target]):
                mark_artifact_root(target, root)
                ensure_new_output(target/'run/value.npz', root).write_bytes(b'value')
            self.assertEqual(validate_output_path(target, root, explicit=True), target)
            with output_scope(root, [target]):
                with self.assertRaises(ValueError):
                    ensure_new_output(root/'1_Data/other/value.npz', root)
                with self.assertRaises(FileExistsError):
                    ensure_new_output(target/'run/value.npz', root)
            with self.assertRaises(ValueError):
                validate_output_path(root/'1_Data', root, explicit=True)

    def test_existing_raw_directory_cannot_be_adopted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing = root/'1_Data/recording'
            existing.mkdir(parents=True)
            (existing/'pressure.csv').write_text('raw')
            with self.assertRaises(ValueError):
                validate_output_path(existing, root, explicit=True)
            self.assertFalse((existing/'.data_process_output.json').exists())

    def test_output_scope_does_not_create_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root/'4_Dataset/new_snapshot'
            with output_scope(root, [target]):
                self.assertFalse(target.exists())
            self.assertFalse(target.exists())
