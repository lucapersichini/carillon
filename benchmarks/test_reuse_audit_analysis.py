import copy
import unittest
from reuse_audit_analysis import SELECTION, summarize


def fixture():
    model='allenai/OLMoE-1B-7B-0924'; revision='6d84c48581ece794365f2b8e9cfb043c68ade9c5'
    return dict(schema='mesh-cloud-real-reuse-audit-v1', model=model, revision=revision,
        selection=dict(selected_experts=SELECTION, selected_count=16, total_model_experts=1024,
                       complete_model_coverage=False, model=model, revision=revision),
        timings=dict(audit_process_seconds=1.),
        audit=dict(schema='mesh-catalog-reuse-audit-v1', block_width=32,
            audited_experts=16, materialized_experts=16, declared_experts=1024,
            complete_model_coverage=False, all_materialized_audited=True,
            limits=dict(census_bytes=256*1024**2), experts=[dict(expert_id=i,
                rows=4096, storage_unique_rows=4096, operation_unique_rows=4096,
                blocks=196608, storage_unique_blocks=196608, operation_unique_blocks=196608,
                coefficients=6291456, scalar_groups=6291456, decoded_bytes=25165824,
                zero_blocks=0, census_envelope_bytes=176947200, elapsed_ms=1.) for i in SELECTION]))


class AuditAnalysisTests(unittest.TestCase):
    def test_unique_control_and_scalar_repetition_are_independent(self):
        data=fixture(); result=summarize(data)
        self.assertEqual(result['reusable_block_operation_fraction'],0.)
        self.assertEqual(result['totals']['coefficients'],100663296)
        for e in data['audit']['experts']:e['scalar_groups']=3145728
        result=summarize(data)
        self.assertEqual(result['scalar_grouping_reduction_fraction'],.5)
        self.assertEqual(result['experts_passing_50pct_structural_gate'],0)

    def test_storage_only_repeats_do_not_imply_operations_reuse(self):
        data=fixture()
        for e in data['audit']['experts']:e['storage_unique_blocks']=1
        result=summarize(data)
        self.assertGreater(result['storage_block_repetition_fraction'],.99)
        self.assertEqual(result['reusable_block_operation_fraction'],0.)

    def test_missing_shape_identity_limits_and_nonfinite_clocks_are_rejected(self):
        for mutate in [lambda d:d['audit']['experts'].pop(),
                       lambda d:d['selection'].update(complete_model_coverage=True),
                       lambda d:d.update(revision='wrong'),
                       lambda d:d['audit']['experts'][0].update(blocks=1),
                       lambda d:d['audit']['experts'][0].update(operation_unique_blocks=1),
                       lambda d:d['audit']['experts'][0].update(scalar_groups=True),
                       lambda d:d['audit']['experts'][1].update(expert_id=True),
                       lambda d:d['audit'].update(declared_experts=1024.),
                       lambda d:d['audit']['experts'][0].update(elapsed_ms=float('nan')),
                       lambda d:d['audit']['experts'][0].update(census_envelope_bytes=10**12)]:
            data=copy.deepcopy(fixture());mutate(data)
            with self.assertRaises(ValueError):summarize(data)


if __name__=='__main__':unittest.main()
