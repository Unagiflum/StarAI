"""Exercise the ZIP helper with fake writers only. Never produce an archive."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import archive_distribution as packaging


class DistributionArchiveTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.directory = self.root / "StarAI"
        self.library = self.directory / "_internal/base_library.zip"
        self.library.parent.mkdir(parents=True)
        self.library.write_bytes(b"library fixture")
        (self.directory / "StarAI.exe").write_bytes(b"program fixture")
        self.writer = self.enterContext(patch.object(packaging.zipfile, "ZipFile"))
        self.archive = self.writer.return_value.__enter__.return_value
        self.errors = self.enterContext(patch("sys.stderr", new_callable=io.StringIO))

    def test_shared_input_retries_before_opening_one_entry(self):
        with (
            patch.object(Path, "open", side_effect=[PermissionError(), io.BytesIO(b"library fixture")]) as read,
            patch.object(packaging.time, "sleep") as wait,
        ):
            packaging.add_tree(self.archive, self.library, self.root)
        self.assertEqual(read.call_count, 2)
        read.assert_called_with("rb")
        wait.assert_called_once_with(0.25)
        self.assertIn(str(self.library), self.errors.getvalue())
        self.archive.open.assert_called_once()
        info, mode = self.archive.open.call_args.args
        self.assertEqual((info.filename, mode), ("StarAI/_internal/base_library.zip", "w"))
        self.assertEqual(info.compress_type, zipfile.ZIP_DEFLATED)
        self.archive.open.return_value.__enter__.return_value.write.assert_called_once_with(b"library fixture")

    def test_permanent_lock_is_bounded_and_other_errors_propagate_immediately(self):
        for error, attempts in ((PermissionError(), 7), (FileNotFoundError(), 1)):
            read = Mock(side_effect=error)
            with self.subTest(error=error), patch.object(packaging.time, "sleep") as wait:
                with self.assertRaises(type(error)):
                    packaging.retry_locked(self.library, read)
                self.assertEqual(read.call_count, attempts)
                self.assertEqual(wait.call_count, attempts - 1)

    def test_only_a_closed_complete_archive_replaces_the_destination(self):
        destination = self.root / "StarAI-windows-x64.zip"

        def publish(target):
            self.writer.return_value.__exit__.assert_called_once_with(None, None, None)
            self.assertEqual(target, destination)

        with patch.object(Path, "replace", side_effect=publish) as replace:
            self.assertEqual(packaging.archive_distribution(self.directory), destination)
        replace.assert_called_once()
        temporary = self.writer.call_args.args[0]
        self.assertEqual(temporary.parent.parent, destination.parent)
        self.assertFalse(temporary.parent.exists())
        self.assertTrue(self.writer.call_args.kwargs["allowZip64"])
        self.assertEqual({c.args[0].filename for c in self.archive.open.call_args_list},
                         {"StarAI/StarAI.exe", "StarAI/_internal/base_library.zip"})

    def test_locked_destination_retries_without_compressing_everything_again(self):
        with (
            patch.object(Path, "replace", side_effect=[PermissionError(), None]) as replace,
            patch.object(packaging.time, "sleep") as wait,
        ):
            packaging.archive_distribution(self.directory)
        self.writer.assert_called_once()
        self.assertEqual(replace.call_count, 2)
        wait.assert_called_once_with(0.25)

    def test_ai_retry_checks_the_smoke_tested_pair_and_executable(self):
        directory = self.root / "dist" / "StarAI_Train"
        native = directory / "_internal" / ".ppo-native"
        native.mkdir(parents=True)
        receipt = self.root / "build" / "smoke-data" / "StarAI_Train-native.json"
        receipt.parent.mkdir(parents=True)
        paths = (native / "starai_ppo.dll", native / "starai_ppo.json", directory / "StarAI_Train.exe")
        for path in paths:
            path.write_bytes(path.name.encode())
        expected = {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        receipt.write_text(json.dumps(expected))
        verified = packaging.verified_files(directory)
        self.assertEqual(verified, {"StarAI_Train/" + k: v for k, v in expected.items()})
        for path in paths:
            with self.subTest(name=path.name):
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "changed after packaged verification"):
                    packaging.verified_files(directory)
                path.write_bytes(path.name.encode())
        self.writer.assert_not_called()

    def test_ai_archive_must_contain_each_verified_file_once_and_unchanged(self):
        name = "StarAI_CPUAI/_internal/.ppo-native/starai_ppo.dll"
        expected = {name: hashlib.sha256(b"correct").hexdigest()}
        for entries in ([], [name, name]):
            self.archive.namelist.return_value = entries
            with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
                packaging.verify_archive(self.root / "pending.zip", expected)
        self.archive.namelist.return_value = [name]
        opened = self.archive.open.return_value
        opened.__enter__.return_value = io.BytesIO(b"wrong")
        with self.assertRaisesRegex(ValueError, "differs"):
            packaging.verify_archive(self.root / "pending.zip", expected)
        opened.__enter__.return_value = io.BytesIO(b"correct")
        packaging.verify_archive(self.root / "pending.zip", expected)

    def test_archive_verification_precedes_publication(self):
        with (
            patch.object(packaging, "verified_files", return_value={"file": "hash"}),
            patch.object(packaging, "verify_archive", side_effect=ValueError("bad pair")),
            patch.object(Path, "replace") as publish,
        ):
            with self.assertRaisesRegex(ValueError, "bad pair"):
                packaging.archive_distribution(self.directory)
            publish.assert_not_called()

    def test_incomplete_tree_or_copy_failure_never_publishes(self):
        with patch.object(Path, "replace") as replace:
            with self.assertRaises(FileNotFoundError):
                packaging.archive_distribution(self.root / "missing")
            self.writer.assert_not_called()
            with patch.object(packaging.shutil, "copyfileobj", side_effect=OSError("disk full")) as copy:
                with self.assertRaisesRegex(OSError, "disk full"):
                    packaging.archive_distribution(self.directory)
                copy.assert_called_once()
            replace.assert_not_called()
            self.assertFalse(self.writer.call_args.args[0].parent.exists())
