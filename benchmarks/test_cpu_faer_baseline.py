import copy
import json
from pathlib import Path
import unittest
from cpu_faer_baseline import MODES,order_for,summarize
class AnalysisTests(unittest.TestCase):
    def fixture(self):
        rows=[dict(kind="environment",schema="synthetic-cpu-faer-v1",optimized_build=True,kernel_threads=1,modes=MODES,rounds=10,iterations=3)]
        for label in ["small","medium","large"]:
            rows.append(dict(kind="case",label=label,max_abs_error_by_mode=[0]*5))
            for round_index in range(10):
                for slot,mode in enumerate(order_for(round_index)):
                    rows.append(dict(kind="sample",label=label,round=round_index,slot=slot,mode=mode,iterations=3,per_request_ms=2 if mode=="reference" else 1,per_step_ms=[.1]*4))
        rows.append(dict(kind="complete",cases=3,windows=150,numeric_checks_passed=True));return rows
    def test_balanced_order_and_valid_summary(self):
        self.assertTrue(all([order_for(r)[slot] for r in range(5)].count(m)==1 for slot in range(5) for m in MODES))
        self.assertTrue(all(x["reference_over_mode_median_ratios"]["faer-all"]==2 for x in summarize(self.fixture(),10,3)))
    def test_incomplete_mismatched_and_nonfinite_rejected(self):
        for change in [lambda r:r.pop(2),lambda r:r[2].update(mode="faer-all"),lambda r:r[-1].update(numeric_checks_passed=False),lambda r:r[0].update(kernel_threads=4),lambda r:r[2].update(per_request_ms=float("nan")),lambda r:r[1].update(max_abs_error_by_mode=[])]:
            r=copy.deepcopy(self.fixture());change(r)
            with self.assertRaises(ValueError):summarize(r,10,3)
    def test_saved_evidence(self):
        base=Path(__file__).resolve().parents[1]/"docs/benchmarks/cpu-faer-results"
        for name in ["initial","repeat"]:
            summary=json.loads((base/f"{name}-summary.json").read_text())
            records=[json.loads(l) for l in (base/f"{name}-raw.jsonl").read_text().splitlines()]
            self.assertEqual(summarize(records,summary["environment"]["rounds"],summary["environment"]["iterations"]),summary["cases"])
if __name__=="__main__":unittest.main()
