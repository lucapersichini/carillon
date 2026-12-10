import copy
import json
from pathlib import Path
import unittest
from generation_bf16_analysis import analyze


class GenerationEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((Path(__file__).resolve().parents[1]/"docs/benchmarks/generation-bf16-windows-final-1.json").read_text())

    def test_full_generation_and_default_selection(self):
        r = analyze(self.data)
        self.assertTrue(r["pass"])
        self.assertEqual(r["timed_generations"], 120)

    def test_detects_changed_default_tokens_or_cache_accounting(self):
        for mutate in (lambda d:d["cases"][1]["accuracy"][2].update(backend="F32(Faer)"),
                       lambda d:d["cases"][0]["accuracy"][1]["tokens"].__setitem__(0,999),
                       lambda d:d["cases"][1]["cache"][2].update(resident_bytes=1)):
            d = copy.deepcopy(self.data)
            mutate(d)
            with self.assertRaises(ValueError): analyze(d)

    def test_preserves_failed_case_without_claiming_timings(self):
        d = copy.deepcopy(self.data)
        d["cases"][0]["accuracy"][0]["pass"] = False
        d["cases"][0]["pass"] = False
        d["cases"][0]["windows"] = []
        d["pass"] = False
        self.assertFalse(analyze(d)["pass"])


if __name__ == "__main__":
    unittest.main()
