"""Validate paired expert timings and retain numerical failures as failures."""
import math
import statistics
from reuse_audit_analysis import SELECTION, integer, seconds


def summarize(report, census):
    if report.get('schema')!='mesh-cloud-real-distributive-bench-v1':raise ValueError('benchmark schema')
    selection=report['selection'];old=census['selection']
    for key in ('model','revision','catalog_sha256'):
        if selection[key]!=old[key]:raise ValueError('not the same authenticated catalog')
    if selection['selected_experts']!=SELECTION or selection['complete_model_coverage'] is not False:
        raise ValueError('selection/coverage drift')
    b=report['benchmark']
    if b['schema']!='mesh-catalog-distributive-bench-v1' or b['complete_model_coverage'] is not False:
        raise ValueError('benchmark scope')
    for key,expected in dict(declared_experts=1024,materialized_experts=16,measured_experts=16,input_vectors=8,rounds=5,iterations=16,kernel_threads=1).items():integer(b[key],expected,expected)
    if b['tolerance']!={'absolute':1e-5,'relative':2e-4}:raise ValueError('tolerance changed')
    experts=b['experts'];previous={e['expert_id']:e for e in census['audit']['experts']}
    if [e['expert_id'] for e in experts]!=SELECTION:raise ValueError('missing/duplicate experts')
    rows=[];all_pass=True
    maxima={key:dict(max_abs=0.,max_tolerance_ratio=0.) for key in ['faer_vs_reference','grouped_vs_reference','grouped_vs_faer']}
    for e in experts:
        integer(e['expert_id'],0,1023)
        for key,expected in dict(input=2048,hidden=1024,coefficients=6291456,dense_payload_bytes=25165824).items():integer(e[key],expected,expected)
        groups=integer(e['groups'],4096,e['coefficients'])
        if groups!=previous[e['expert_id']]['scalar_groups']:raise ValueError('group count differs from census')
        expected=8*groups+2*e['coefficients']+4*(2*e['hidden']+e['input']+6)
        if e['grouped_payload_bytes']!=expected or e['co_resident_weight_payload_bytes']!=expected+e['dense_payload_bytes']:
            raise ValueError('payload accounting')
        for value in e['setup_ms'].values():seconds(value)
        if len(e['accuracy'])!=8:raise ValueError('accuracy coverage')
        pass_expert=True
        for i,a in enumerate(e['accuracy']):
            if integer(a['input'],0,7)!=i:raise ValueError('input order')
            good=True
            for key in maxima:
                absolute=seconds(a[key]['max_abs']);ratio=seconds(a[key]['max_tolerance_ratio'])
                maxima[key]['max_abs']=max(maxima[key]['max_abs'],absolute)
                maxima[key]['max_tolerance_ratio']=max(maxima[key]['max_tolerance_ratio'],ratio)
                good &= ratio<=1.
            if a['pass'] is not good:raise ValueError('misreported numerical status')
            pass_expert &= good
        if e['accuracy_passed'] is not pass_expert:raise ValueError('expert accuracy status')
        all_pass &= pass_expert
        windows=e['windows']
        if len(windows)!=20:raise ValueError('window count')
        values={'faer':[],'distributive':[]};paired=[]
        for r in range(5):
            expected=['faer','distributive','distributive','faer'] if r%2==0 else ['distributive','faer','faer','distributive']
            local={'faer':[],'distributive':[]}
            for slot,method in enumerate(expected):
                w=windows[r*4+slot]
                if w['round']!=r or w['slot']!=slot or w['method']!=method or w['iterations']!=16:raise ValueError('paired order/iterations')
                wall=seconds(w['wall_ms']);call=seconds(w['per_call_ms'])
                if wall<=0 or call<=0 or not math.isclose(call,wall/16,rel_tol=1e-9,abs_tol=1e-12):raise ValueError('invalid timing')
                values[method].append(call);local[method].append(call)
            paired.append(statistics.mean(local['distributive'])/statistics.mean(local['faer']))
        f=statistics.median(values['faer']);g=statistics.median(values['distributive'])
        rows.append(dict(expert_id=e['expert_id'],accuracy_passed=pass_expert,faer_median_ms=f,grouped_median_ms=g,
            grouped_over_faer=g/f,paired_round_ratios=paired,dense_bytes=e['dense_payload_bytes'],grouped_bytes=e['grouped_payload_bytes'],
            grouped_over_dense_payload=e['grouped_payload_bytes']/e['dense_payload_bytes'],setup_ms=e['setup_ms']))
    if b['all_accuracy_checks_passed'] is not all_pass:raise ValueError('aggregate accuracy status')
    peak=integer(b['process_peak_rss_kib'],1,32*1024*1024)
    return dict(schema='mesh-real-distributive-summary-v1',measured_experts=16,complete_model_coverage=False,
        all_accuracy_checks_passed=all_pass,accuracy_maxima=maxima,experts=rows,
        experts_grouped_faster=sum(e['accuracy_passed'] and e['grouped_median_ms']<e['faer_median_ms'] for e in rows),
        experts_grouped_10pct_faster_every_round=sum(e['accuracy_passed'] and all(x<.9 for x in e['paired_round_ratios']) for e in rows),
        windows=320,timed_calls=5120,input_vectors_checked=128,output_values_per_comparison=262144,
        process_peak_rss_kib=peak,
        scope='single-thread resident expert kernels on synthetic vectors; no full generation, routing-weighted aggregate or token-rate claim')


if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('report',type=Path);p.add_argument('census',type=Path);a=p.parse_args()
    def read(path):
        with path.open('rb') as stream:data=stream.read(2*1024**2+1)
        if len(data)>2*1024**2:raise ValueError('metadata bound')
        return json.loads(data)
    print(json.dumps(summarize(read(a.report),read(a.census)),indent=2))
