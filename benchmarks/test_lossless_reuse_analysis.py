import copy
import json
from pathlib import Path
import unittest

from lossless_reuse_analysis import analyze


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((Path(__file__).resolve().parents[1]/"docs/benchmarks/lossless-reuse-windows-simd-repeat.json").read_text())

    def test_preserves_failed_campaign_and_exact_storage_results(self):
        result = analyze(self.data)
        self.assertFalse(result["all_accuracy_passed"])
        self.assertGreater(result["failed_checks"], 0)
        self.assertEqual(result["timed_calls"], 3360)
        self.assertEqual(result["storage_bit_checks"], 160)

    def test_rejects_missing_windows_and_altered_pairing(self):
        for mutate in (lambda d:d["cases"][0]["windows"].pop(),
                       lambda d:d["cases"][0]["windows"][0].update(method="shared-pairs")):
            data = copy.deepcopy(self.data)
            mutate(data)
            with self.assertRaises(ValueError):
                analyze(data)

    def test_rejects_hidden_numerical_failure_and_invented_payload(self):
        data = copy.deepcopy(self.data)
        failed = next(c for case in data["cases"] for c in case["accuracy"] if not c["pass"])
        failed["pass"] = True
        with self.assertRaises(ValueError):
            analyze(data)
        data = copy.deepcopy(self.data)
        data["cases"][0]["summary"][3]["payload_bytes_per_expert"] -= 1
        with self.assertRaises(ValueError):
            analyze(data)


if __name__ == "__main__":
    unittest.main()
