"""Evidence integrity tests; no models, hardware detection or network access."""
import copy
import importlib.util
import json
import unittest
from pathlib import Path

spec=importlib.util.spec_from_file_location("cpu_gated",Path(__file__).with_name("summarize-cpu-gated.py"))
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
EVIDENCE=Path(__file__).resolve().parents[1]/"docs/benchmarks/cpu-gated-kernels-results.json"

class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.raw=json.loads(EVIDENCE.read_text(encoding="utf-8"))["campaign"]

    def test_saved_samples_and_model_oracle_validate(self):
        result=module.analyze(self.raw)
        self.assertEqual(result["accepted_predictions"],8)
        self.assertEqual(len(result["hot_summaries"]),7)
        self.assertEqual(result["campaign"]["hot"]["records"][-1]["windows"],168)

    def test_missing_or_unbalanced_windows_and_changed_tolerance_are_rejected(self):
        def bad_order(r):
            sample=next(x for x in r["hot"]["records"] if x["kind"]=="sample")
            sample["kernel"]="matrix"
        def bad_tolerance(r):
            r["generation"][1]["report"]["runs"][0]["comparison"]["absolute_tolerance"]=.1
        for mutate in (lambda r:r["hot"]["records"].pop(2),bad_order,bad_tolerance,
                       lambda r:r["generation"][0]["report"]["generated_ids"].append(1)):
            raw=copy.deepcopy(self.raw);mutate(raw)
            with self.assertRaises(ValueError):module.analyze(raw)

    def test_nonfinite_budgets_and_unknown_private_metadata(self):
        self.raw["hostname"]="private-metadata-must-not-escape"
        self.raw["generation"][0]["report"]["source_path"]="private-metadata-must-not-escape"
        self.assertNotIn("private-metadata-must-not-escape",json.dumps(module.analyze(self.raw)))
        raw=copy.deepcopy(self.raw)
        raw["generation"][0]["report"]["cache"]["peak_resident_bytes"]=2**63
        with self.assertRaises(ValueError):module.analyze(raw)
        self.raw["hot"]["records"][1]["setup_ms"]=float("nan")
        with self.assertRaises(ValueError):module.analyze(self.raw)

if __name__=="__main__":unittest.main()
