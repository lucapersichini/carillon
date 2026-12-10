import copy
import unittest
from distributive_analysis import summarize
from reuse_audit_analysis import SELECTION


def fixture():
    selection=dict(model='fixed',revision='pinned',catalog_sha256='verified',selected_experts=SELECTION,complete_model_coverage=False)
    old=dict(selection=selection,audit=dict(experts=[dict(expert_id=i,scalar_groups=3500000) for i in SELECTION]))
    expert=[]
    for i in SELECTION:
        accuracy=[dict(input=v,**{k:dict(max_abs=0.,max_tolerance_ratio=0.) for k in ['faer_vs_reference','grouped_vs_reference','grouped_vs_faer']},pass_=True) for v in range(8)]
        for a in accuracy:a['pass']=a.pop('pass_')
        windows=[]
        for r in range(5):
            order=['faer','distributive','distributive','faer'] if r%2==0 else ['distributive','faer','faer','distributive']
            for slot,m in enumerate(order):
                call=.5 if m=='faer' else 1.
                windows.append(dict(round=r,slot=slot,method=m,iterations=16,wall_ms=call*16,per_call_ms=call))
        payload=8*3500000+2*6291456+4*(4096+6)
        expert.append(dict(expert_id=i,input=2048,hidden=1024,coefficients=6291456,groups=3500000,
            dense_payload_bytes=25165824,grouped_payload_bytes=payload,co_resident_weight_payload_bytes=payload+25165824,
            setup_ms=dict(group_build=10.),accuracy=accuracy,accuracy_passed=True,windows=windows))
    b=dict(schema='mesh-catalog-distributive-bench-v1',complete_model_coverage=False,
        declared_experts=1024,materialized_experts=16,measured_experts=16,input_vectors=8,rounds=5,iterations=16,kernel_threads=1,
        tolerance=dict(absolute=1e-5,relative=2e-4),experts=expert,all_accuracy_checks_passed=True,process_peak_rss_kib=100000)
    return dict(schema='mesh-cloud-real-distributive-bench-v1',selection=selection,benchmark=b),old


class AnalysisTests(unittest.TestCase):
    def test_slowdown_and_payload_overhead_are_retained(self):
        data,old=fixture();r=summarize(data,old)
        self.assertEqual(r['experts_grouped_faster'],0)
        self.assertEqual(r['experts'][0]['grouped_over_faer'],2.)
        self.assertGreater(r['experts'][0]['grouped_over_dense_payload'],1.)
    def test_accuracy_failure_is_preserved_instead_of_hidden(self):
        data,old=fixture();e=data['benchmark']['experts'][0];a=e['accuracy'][0]
        a['grouped_vs_faer']['max_tolerance_ratio']=2.;a['pass']=False;e['accuracy_passed']=False
        data['benchmark']['all_accuracy_checks_passed']=False
        self.assertFalse(summarize(data,old)['all_accuracy_checks_passed'])
    def test_bad_order_counts_metadata_and_nonfinite_times_fail(self):
        for change in [lambda d:d['benchmark']['experts'][0]['windows'].pop(),
                       lambda d:d['benchmark']['experts'][0]['windows'][0].update(method='distributive'),
                       lambda d:d['benchmark']['experts'][0]['windows'][0].update(wall_ms=float('nan')),
                       lambda d:d['benchmark']['experts'][0].update(groups=1),
                       lambda d:d['benchmark'].update(kernel_threads=2),
                       lambda d:d['benchmark'].update(all_accuracy_checks_passed=False),
                       lambda d:d['selection'].update(catalog_sha256='different')]:
            d,old=fixture();d=copy.deepcopy(d);change(d)
            with self.assertRaises(ValueError):summarize(d,old)


if __name__=='__main__':unittest.main()
