import copy
import json
from pathlib import Path
import unittest
from cpu_parallel_baseline import order_for, summarize

class AnalysisTests(unittest.TestCase):
    def fixture(self):
        rows=[dict(kind="environment",schema="synthetic-cpu-parallel-v1",optimized_build=True,kernel="reference",rounds=8,iterations=3)]
        for label in ["small","medium","large"]:
            for top_k in [2,4]:
                rows.append(dict(kind="case",label=label,top_k=top_k,max_abs_error=0))
                for round_index in range(8):
                    for slot,workers in enumerate(order_for(round_index)):
                        rows.append(dict(kind="sample",label=label,top_k=top_k,round=round_index,slot=slot,workers=workers,iterations=3,per_request_ms=4/(workers or 1),per_step_ms=[.1]*4))
        rows.append(dict(kind="complete",cases=6,windows=192,exact_checks_passed=True))
        return rows
    def test_balanced_slots_and_valid_results(self):
        self.assertTrue(all([order_for(r)[slot] for r in range(4)].count(w)==1 for slot in range(4) for w in [0,1,2,4]))
        result=summarize(self.fixture(),8,3)
        self.assertEqual(len(result),6)
        self.assertTrue(all(r["serial_over_pool_median_ratios"]["4"]==4 for r in result))
    def test_bad_order_missing_windows_numeric_and_debug_rejected(self):
        for change in [lambda r:r.pop(2), lambda r:r[2].update(workers=4),lambda r:r[2].update(per_request_ms=float("nan")),lambda r:r[-1].update(exact_checks_passed=False),lambda r:r[1].update(max_abs_error=1e-7),lambda r:r[0].update(optimized_build=False)]:
            rows=copy.deepcopy(self.fixture());change(rows)
            with self.assertRaises(ValueError):summarize(rows,8,3)
    def test_saved_evidence(self):
        base=Path(__file__).resolve().parents[1]/"docs/benchmarks/cpu-parallel-results"
        summary=json.loads((base/"summary.json").read_text())
        rows=[json.loads(line) for line in (base/"raw.jsonl").read_text().splitlines()]
        self.assertEqual(summarize(rows,summary["environment"]["rounds"],summary["environment"]["iterations"]),summary["cases"])

if __name__=="__main__":unittest.main()
