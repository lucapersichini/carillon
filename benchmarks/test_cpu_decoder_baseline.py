import copy
import unittest
from cpu_decoder_baseline import summarize

class SummaryTests(unittest.TestCase):
    def fixture(self):
        rows=[dict(kind="environment",schema="synthetic-cpu-decoder-v1",optimized_build=True,rounds=1,iterations=2)]
        for label in ["small","medium","large"]:
            rows.append(dict(kind="case",label=label))
            for slot,kernel in enumerate(["reference","matrix","matrix","reference"]):
                rows.append(dict(kind="sample",label=label,round=0,slot=slot,kernel=kernel,iterations=2,per_request_ms=2 if kernel=="reference" else 1,per_step_ms=[.1]*4))
        rows.append(dict(kind="complete",cases=3,windows=12,numeric_checks_passed=True));return rows
    def test_matched_windows_and_ratio(self):
        result=summarize(self.fixture(),1,2)
        self.assertEqual(len(result),3);self.assertTrue(all(x["reference_over_matrix_median_ratio"]==2 for x in result))
    def test_missing_duplicate_reordered_or_incomplete_results_rejected(self):
        for change in [lambda r:r.pop(2),lambda r:r[2].update(slot=1),lambda r:r[2].update(kernel="matrix"),lambda r:r[-1].update(numeric_checks_passed=False),lambda r:r[0].update(optimized_build=False),lambda r:r[1].update(label="medium")]:
            rows=copy.deepcopy(self.fixture());change(rows)
            with self.assertRaises(ValueError):summarize(rows,1,2)
    def test_published_evidence_recomputes_without_running_model(self):
        import json
        from pathlib import Path
        base=Path(__file__).resolve().parents[1]/"docs/benchmarks/cpu-decoder-results"
        for name in ["initial","extended"]:
            summary=json.loads((base/f"{name}-summary.json").read_text())
            records=[json.loads(line) for line in (base/f"{name}-raw.jsonl").read_text().splitlines()]
            actual=summarize(records,summary["environment"]["rounds"],summary["environment"]["iterations"])
            self.assertEqual(actual,summary["cases"])

    def test_nonfinite_or_invalid_costs_rejected(self):
        for value in [0,-1,float("nan"),float("inf")]:
            rows=self.fixture();rows[2]["per_request_ms"]=value
            with self.assertRaises(ValueError):summarize(rows,1,2)
        rows=self.fixture();rows[2]["per_step_ms"]=[1]
        with self.assertRaises(ValueError):summarize(rows,1,2)

if __name__=="__main__":unittest.main()
