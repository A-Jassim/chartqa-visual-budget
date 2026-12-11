import json
import tempfile
import unittest
from pathlib import Path

from chartqa_budget.phase4 import read_run


class RunAnalysisTests(unittest.TestCase):
    def create_run(self, root, status="complete", missing=False):
        (root / "config.json").write_text(json.dumps({"repeats": 2}))
        (root / "status.json").write_text(json.dumps({"status": status}))
        rows = []
        for eid in ["a", "b"]:
            for policy in ["256", "512", "adaptive"]:
                for repeat in range(2):
                    if missing and eid == "a" and policy == "512" and repeat == 1:
                        continue
                    rows.append(
                        {
                            "status": "ok",
                            "example_id": eid,
                            "image_sha256": eid,
                            "policy": policy,
                            "repeat": repeat,
                            "correct": int(eid == "a"),
                            "visual_tokens": 256,
                            "e2e_s": 1 + 2 * repeat,
                            "prediction": "yes",
                        }
                    )
        (root / "measurements.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    def test_complete_run_uses_repeats_for_latency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.create_run(root)
            _, raw, first, vectors = read_run(root)
            self.assertEqual(len(raw), 12)
            self.assertEqual(len(first), 6)
            self.assertEqual(vectors["512"].correct.mean(), 0.5)
            self.assertEqual(vectors["512"].latency_mean_s.mean(), 2)

    def test_incomplete_run_is_not_reported_as_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.create_run(root, status="failed")
            with self.assertRaises(ValueError):
                read_run(root)

    def test_missing_repeat_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.create_run(root, missing=True)
            with self.assertRaises(AssertionError):
                read_run(root)


if __name__ == "__main__":
    unittest.main()
