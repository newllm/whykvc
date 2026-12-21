"""Regression tests for trace selection and asset versioning."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build
import collect_traces
import validation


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


class LessonTests(unittest.TestCase):
    def test_engine_lab_outputs(self):
        for key in ("vllm", "sglang", "llamacpp"):
            lab = build.build_engine_lab(key)
            for row in lab["calc"]["samples"]:
                x, y = map(int, row[:2])
                if key == "vllm":
                    shared = y // 16
                    saved = (x - 1) * shared
                    self.assertEqual(list(map(int, row[2:4])), [shared, x * 256 - saved])
                    self.assertAlmostEqual(float(row[4]), saved * 16 * 98304 / 1e9, places=6)
                elif key == "sglang":
                    hits = min(x, y) // 16 * 16
                    self.assertEqual(list(map(int, row[2:])), [hits, 8192 - hits])
                else:
                    self.assertEqual(list(map(int, row[2:4])), [x // y, x // y - 8500])
                    self.assertAlmostEqual(float(row[4]), x * 98304 / 1e9, places=3)

    def test_hicache_keeps_local_prefix_when_skipping_l3(self):
        sim = validation.hicache_sim
        self.assertEqual((sim.CONTEXT, sim.NEW, sim.PAGE, sim.PCIE_GBPS), (32768, 512, 64, 32))
        rows = list(sim.samples())
        self.assertEqual(len({(r["name"], r["rate"]) for r in rows}), 24)
        for r in rows:
            a, b, c = r["prefix"]
            self.assertEqual(r["local"], sim.estimate((a, b, 0), r["rate"])["total"])
            self.assertAlmostEqual(r["total"], r["fetch"] + r["restore"] + r["prefill"])
            if c and r["rate"] in (0.25, 10):
                self.assertEqual(r["total"] < r["local"], r["rate"] == 10)

    def test_topic_grid_rejects_wrong_answer_and_missing_point(self):
        d = build.build_doc_sim("infra")
        validation.topic("infra", d)
        with self.assertRaises(AssertionError):
            validation.topic("infra", {**d, "simOutput": d["simOutput"].rsplit("\n", 1)[0]})
        q = d["lesson"]["quiz"][1]
        q["answer"] = (q["answer"] + 1) % len(q["options"])
        with self.assertRaisesRegex(AssertionError, "quiz and sim"):
            validation.topic("infra", d)

    def test_parameter_drift_names_source(self):
        data = {name: json.loads(Path(__file__).with_name(name + ".json").read_text(encoding="utf-8"))
                for name in ("mooncake", "kveval")}
        data["anatomy"] = build.build_anatomy()
        validation.check_anchors(data)
        data["kveval"]["model"]["kvKiB"] += 1
        with self.assertRaisesRegex(AssertionError, "kveval.json model.kvKiB"):
            validation.check_anchors(data)

    def test_only_affected_bank_changes(self):
        pedagogy = json.loads(Path(__file__).with_name("pedagogy.json").read_text(encoding="utf-8"))
        d = {"think": pedagogy, "lessons": pedagogy["lessons"]}
        old = validation.bank_versions(d)
        d["lessons"]["kv"]["extraQuiz"][0]["q"] += "?"
        new = validation.bank_versions(d)
        self.assertEqual([key for key in new if old[key] != new[key]], ["kv.quiz"])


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
