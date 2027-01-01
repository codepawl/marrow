"""Exercise the updater's file and cache boundaries without a GitHub dependency."""
import io
import json
import os
from pathlib import Path
import stat
import sys
import tarfile
import tempfile
import time
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import marrow_bundle as bundle
import marrow_update as update


class UpdateTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory(prefix="marrow updater ")
        self.addCleanup(workspace.cleanup)
        self.base = Path(workspace.name)
        self.root = self.base / "portable install"
        self.bin = self.root / "build"
        self.bin.mkdir(parents=True)
        self.data = {"version": "0.3.9", "target": "windows-x86_64"}
        (self.bin / "marrow-release.json").write_text(json.dumps(self.data))

    def test_versions(self):
        self.assertGreater(update.version("0.3.10"), update.version("0.3.9"))
        self.assertGreater(update.version("1.0.0"), update.version("0.99.99"))
        for invalid in ("0.3", "0.3.10-rc1", "1.0.0/evil", "00.1.0", "a", None):
            with self.assertRaises(ValueError):
                update.version(invalid)

    def test_marker_is_bound_to_bundle(self):
        self.assertEqual(update.manifest(self.root, self.bin), self.data)
        self.assertIsNone(update.manifest(self.base, self.bin))
        (self.root / ".git").mkdir()
        self.assertIsNone(update.manifest(self.root, self.bin))

    def test_cache_expiry_and_corruption(self):
        cache = self.base / "home" / "updates.json"
        self.assertIsNone(update.read_cache(cache))
        update.save(cache, dict(checked=time.time(), latest="0.3.10"))
        self.assertEqual(update.read_cache(cache)["latest"], "0.3.10")
        update.save(cache, dict(checked=time.time() - update.DAY, latest="0.3.10"))
        self.assertIsNone(update.read_cache(cache))
        for data in ("{", "null", "[]", '{"latest":"x"}'):
            cache.write_text(data)
            self.assertIsNone(update.read_cache(cache))

    def test_checksum_is_bound_to_selected_bundle(self):
        file = self.base / "marrow-0.3.10-macos-arm64.tar.gz"
        digest = "ad" * 32
        self.assertEqual(bundle.checksum(file, f"{digest} *{file.name}\n"), digest)
        for bad in (f"{digest} *other.zip", f"{digest[:32]} *{file.name}", f"{digest} *{file.name}\nextra"):
            with self.assertRaises(ValueError):
                bundle.checksum(file, bad)

    def test_archive_paths(self):
        for name in ("elsewhere", "/abs", "x/../escape", "x/a/../../b", "x/C:/file", "x/nul",
                     "x/bad.", "x/file:stream", "x/dir//file", "x/..\\outside"):
            with self.assertRaises(ValueError, msg=name):
                bundle.destination(self.base / "x", name)

    def test_zip_rejects_link(self):
        path = self.base / "bad.zip"
        link = zipfile.ZipInfo("marrow-1.0.0/link")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        with zipfile.ZipFile(path, "w") as z:
            z.writestr(link, "../../outside")
        with self.assertRaises(ValueError):
            bundle.unpack(path, "1.0.0")

    def test_tar_rejects_link(self):
        path = self.base / "bad.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            link = tarfile.TarInfo("marrow-1.0.0/link")
            link.type = tarfile.SYMTYPE
            link.linkname = "../../outside"
            tar.addfile(link)
        with self.assertRaises(ValueError):
            bundle.unpack(path, "1.0.0")

    def test_tar_executable(self):
        path = self.base / "bundle.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            entry = tarfile.TarInfo("marrow-1.0.0/build/tool")
            entry.size = 4
            entry.mode = 0o4755
            tar.addfile(entry, io.BytesIO(b"test"))
        file = bundle.unpack(path, "1.0.0") / "build/tool"
        self.assertEqual(file.read_bytes(), b"test")
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(file.stat().st_mode), 0o755)

    def test_failed_swap_restores_previous_tree(self):
        backup = self.base / "previous"
        with self.assertRaises(FileNotFoundError):
            bundle.activate(self.root, self.base / "missing", backup)
        self.assertEqual(update.manifest(self.root, self.bin), self.data)
        self.assertFalse(backup.exists())

    def test_swap_preserves_old_tree_and_refuses_overwrite(self):
        backup = self.base / "previous"
        stage = self.base / "staged"
        stage.mkdir()
        (stage / "new").write_text("ready")
        bundle.activate(self.root, stage, backup)
        self.assertEqual((self.root / "new").read_text(), "ready")
        self.assertEqual(update.manifest(backup, backup / "build"), self.data)
        with self.assertRaises(ValueError):
            bundle.activate(self.root, stage, backup)

    def test_update_lock_and_changed_version(self):
        lock = self.root.with_name("." + self.root.name + ".updating")
        lock.mkdir()
        with self.assertRaisesRegex(ValueError, "Another update"):
            bundle.install(self.root, "0.3.9", "0.3.10", "windows-x86_64")
        lock.rmdir()
        with self.assertRaisesRegex(ValueError, "installation changed"):
            bundle.install(self.root, "0.3.8", "0.3.10", "windows-x86_64")
        self.assertFalse(lock.exists())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    unittest.main()
