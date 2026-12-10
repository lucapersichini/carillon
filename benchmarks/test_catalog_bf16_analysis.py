import copy
import json
from pathlib import Path
import unittest
from catalog_bf16_analysis import analyze


class CacheEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((Path(__file__).resolve().parents[1]/"docs/benchmarks/catalog-bf16-windows-1.json").read_text())

    def test_successful_trace_counts_and_capacity(self):
        r = analyze(self.data)
        self.assertTrue(r["pass"])
        self.assertEqual(r["inferences"], 96)
        self.assertEqual(r["expert_invocations"], 192)

    def test_rejects_budget_counter_phase_or_order_changes(self):
        for mutate in (lambda d:d["records"][0]["cache"].update(resident_bytes=0),
                       lambda d:d["records"][0]["profile"]["sha256"].update(calls=0),
                       lambda d:d["records"][0]["calls"][0]["cache"].update(hits=1),
                       lambda d:d["records"][0].update(method="bf16")):
            data = copy.deepcopy(self.data)
            mutate(data)
            with self.assertRaises(ValueError): analyze(data)

    def test_preserves_an_honestly_reported_numerical_failure(self):
        data = copy.deepcopy(self.data)
        data["records"][0]["calls"][0].update(max_tolerance_ratio=2, **{"pass":False})
        data["records"][0]["pass"] = False
        data["pass"] = False
        self.assertFalse(analyze(data)["pass"])
        data["records"][0]["calls"][0]["pass"] = True
        with self.assertRaises(ValueError): analyze(data)


if __name__ == "__main__":
    unittest.main()
