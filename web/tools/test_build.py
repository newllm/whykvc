"""Regression tests for trace selection and asset versioning."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build
import collect_traces


class TraceTests(unittest.TestCase):
    def test_missing_torch(self):
        with patch.dict(sys.modules, {"torch": None}):
            self.assertEqual(collect_traces.build()["source"], "analytic")

    def test_demo_errors_propagate(self):
        with patch.dict(sys.modules, {"torch": object()}):
            for error in (AssertionError("mismatch"), RuntimeError("invalid shape"),
                          ModuleNotFoundError(name="torch._C")):
                with self.subTest(error=error), patch.object(collect_traces, "torch_trace", side_effect=error):
                    with self.assertRaises(type(error)):
                        collect_traces.build()


class VersionTests(unittest.TestCase):
    def test_versions_follow_content(self):
        with tempfile.TemporaryDirectory() as root:
            web = Path(root)
            (web / "assets").mkdir()
            js = web / "assets/app.js"
            js.write_text("one")
            (web / "assets/style.css").write_text("body{}")
            page = web / "index.html"
            page.write_text('<script src="assets/app.js?v=old"></script>\n<link href="assets/style.css">')
            build.version_assets(web)
            first = page.read_text()
            self.assertEqual(first.count("?v="), 2)
            build.version_assets(web)
            self.assertEqual(first, page.read_text())
            js.write_text("two")
            build.version_assets(web)
            self.assertNotEqual(first.splitlines()[0], page.read_text().splitlines()[0])
            self.assertEqual(first.splitlines()[1], page.read_text().splitlines()[1])


if __name__ == "__main__":
    unittest.main()
