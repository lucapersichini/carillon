import copy
import json
from pathlib import Path
import unittest
from bf16_adapter_analysis import analyze


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((Path(__file__).resolve().parents[1]/"docs/benchmarks/bf16-adapter-windows-1.json").read_text())

    def test_keeps_contract_and_failed_legacy_separate(self):
        result = analyze(self.data)
        self.assertTrue(result["adapter_contract_passed"])
        self.assertFalse(result["legacy_parity_passed"])
        self.assertEqual(result["auto_portable_bits_equal"], 96)
        self.assertEqual(result["strictly_admitted_cases"], 20)

    def test_rejects_hidden_failure_or_duplicate_case(self):
        d = copy.deepcopy(self.data)
        next(c for c in d["cases"] if not c["legacy_parity_passed"])["legacy_parity_passed"] = True
        with self.assertRaises(ValueError): analyze(d)
        d = copy.deepcopy(self.data)
        d["cases"][1] = d["cases"][0]
        with self.assertRaises(ValueError): analyze(d)

    def test_rejects_payload_or_window_tampering(self):
        for mutate in (lambda d:d["cases"][0].update(bf16_payload_bytes=1),
                       lambda d:d["cases"][0]["windows"][0].update(method="faer")):
            d = copy.deepcopy(self.data)
            mutate(d)
            with self.assertRaises(ValueError): analyze(d)


if __name__ == "__main__":
    unittest.main()
