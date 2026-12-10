import copy
import unittest
from compare_auto_generation import compare


def fixtures():
    reference = dict(schema="mesh-cloud-generation-v1", dispatch="local", cpu_backend="reference",
                     kernel_threads=1, catalog_model_id="a"*64, prompt_tokens=[1], cache_budget_bytes=420,
                     generated_tokens=[2], route_trace=[dict(layer=0, ids=[1, 2])], wall_ms=20,
                     steps=[dict(step=0, token=2, wall_ms=19, logits=[0.0, 1.0, 2.0])])
    faer, auto = copy.deepcopy(reference), copy.deepcopy(reference)
    faer.update(cpu_backend="faer", dense_backend="Faer", selected_expert_backend="F32(Faer)", wall_ms=10)
    auto.update(cpu_backend="auto", dense_backend="Faer", selected_expert_backend="OriginalBf16(Auto)", wall_ms=8)
    return reference, faer, auto


class AutoComparisonTests(unittest.TestCase):
    def test_matched_work_and_one_step_has_no_decode_estimate(self):
        result = compare(*fixtures())
        self.assertTrue(result["passed"])
        self.assertEqual(result["accuracy"][1]["logits"], 3)
        self.assertIsNone(result["subsequent_prediction_median_ms"]["auto"])

    def test_numerical_failure_is_preserved(self):
        docs = fixtures()
        docs[2]["steps"][0]["logits"][0] = .1
        self.assertFalse(compare(*docs)["passed"])

    def test_rejects_unmatched_work_or_silent_fallback(self):
        changes = dict(catalog_model_id="b"*64, prompt_tokens=[3], cache_budget_bytes=421,
                       generated_tokens=[1], route_trace=[], selected_expert_backend="F32(Faer)",
                       dense_backend="Reference", kernel_threads=2, dispatch="parallel")
        for key, value in changes.items():
            with self.subTest(key=key):
                docs = fixtures(); docs[2][key] = value
                with self.assertRaises(ValueError):
                    compare(*docs)
