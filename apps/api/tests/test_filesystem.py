import os
import tempfile
import unittest
from pathlib import Path

from file_tools import (
    SandboxError,
    create_folder,
    list_files,
    read_file,
    resolve_sandbox_path,
    write_file,
)


class TestFilesystem(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()

    def tearDown(self):
        self.tmp.cleanup()

    def test_normal_operations_inside_workplace(self):
        res = create_folder("sub", root=self.root)
        self.assertTrue(res.ok)
        res = write_file("sub/a.txt", "halo", root=self.root)
        self.assertTrue(res.ok)
        res = list_files(".", root=self.root)
        self.assertTrue(res.ok)
        names = [e["name"] for e in res.data["entries"]]
        self.assertIn("sub", names)
        res = read_file("sub/a.txt", root=self.root)
        self.assertTrue(res.ok)
        self.assertEqual(res.data["content"], "halo")

    def test_reject_traversal_and_absolute(self):
        with self.assertRaises(SandboxError):
            resolve_sandbox_path("../x.txt", self.root)
        with self.assertRaises(SandboxError):
            resolve_sandbox_path("/etc/passwd", self.root)
        res = write_file("../luar.txt", "x", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "path_outside_sandbox")

    def test_reject_symlink_outside(self):
        outside = Path(tempfile.mkdtemp()).resolve()
        try:
            link = self.root / "link"
            os.symlink(outside, link)
            res = read_file("link/secret.txt", root=self.root)
            self.assertFalse(res.ok)
            self.assertIn(res.error_type, {"symlink_rejected", "path_outside_sandbox"})
        finally:
            outside.rmdir()

    def test_no_overwrite_unless_allowed(self):
        write_file("a.txt", "v1", root=self.root)
        res = write_file("a.txt", "v2", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "already_exists")
        res2 = write_file("a.txt", "v2", overwrite=True, root=self.root)
        self.assertTrue(res2.ok)
        self.assertEqual(read_file("a.txt", root=self.root).data["content"], "v2")

    def test_read_large_file_paginated(self):
        big = "A" * 5000
        write_file("big.txt", big, overwrite=True, root=self.root)
        res = read_file("big.txt", offset=0, max_bytes=1000, root=self.root)
        self.assertTrue(res.ok)
        self.assertTrue(res.data["truncated"])
        self.assertEqual(res.data["next_offset"], 1000)
        self.assertEqual(len(res.data["content"]), 1000)

    def test_atomic_write_no_partial(self):
        res = write_file("atomic.txt", "abc", overwrite=True, root=self.root)
        self.assertTrue(res.ok)
        content = read_file("atomic.txt", root=self.root).data["content"]
        self.assertEqual(content, "abc")


if __name__ == "__main__":
    unittest.main()