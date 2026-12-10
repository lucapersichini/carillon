"""Strict structural validation; never interprets counts as measured speedup."""
import math

SELECTION = [layer * 64 + expert for layer in (0, 5, 10, 15) for expert in (0, 1, 31, 63)]


def integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('invalid census integer')
    return value


def seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError('invalid census clock')
    return value


def summarize(report):
    if report.get('schema') != 'mesh-cloud-real-reuse-audit-v1':
        raise ValueError('unsupported cloud census')
    selected = report['selection']
    if selected.get('selected_experts') != SELECTION or selected.get('selected_count') != 16:
        raise ValueError('selection drift')
    for expert in selected['selected_experts']:
        integer(expert, 0, 1023)
    integer(selected['selected_count'], 16, 16)
    integer(selected['total_model_experts'], 1024, 1024)
    if selected.get('complete_model_coverage') is not False or selected.get('total_model_experts') != 1024:
        raise ValueError('coverage drift')
    if report.get('model') != 'allenai/OLMoE-1B-7B-0924' or report.get('revision') != '6d84c48581ece794365f2b8e9cfb043c68ade9c5':
        raise ValueError('checkpoint identity drift')
    if selected.get('model') != report['model'] or selected.get('revision') != report['revision']:
        raise ValueError('selection identity drift')
    a = report['audit']
    if a.get('schema') != 'mesh-catalog-reuse-audit-v1' or a.get('block_width') != 32:
        raise ValueError('audit semantics drift')
    if a.get('audited_experts') != 16 or a.get('materialized_experts') != 16 or a.get('declared_experts') != 1024 or a.get('complete_model_coverage') is not False or a.get('all_materialized_audited') is not True:
        raise ValueError('audit coverage drift')
    for key, expected in dict(audited_experts=16, materialized_experts=16, declared_experts=1024, block_width=32).items():
        integer(a[key], expected, expected)
    experts = a['experts']
    if [e['expert_id'] for e in experts] != SELECTION:
        raise ValueError('missing, duplicate or reordered experts')
    totals = {key: 0 for key in ('rows', 'storage_unique_rows', 'operation_unique_rows',
              'blocks', 'storage_unique_blocks', 'operation_unique_blocks',
              'zero_blocks', 'coefficients', 'scalar_groups', 'decoded_bytes')}
    for e in experts:
        integer(e['expert_id'], 0, 1023)
        for key, expected in dict(rows=4096, blocks=196608, coefficients=6291456, decoded_bytes=25165824).items():
            if integer(e[key], expected, expected) != expected:
                raise ValueError('shape/count mismatch')
        sr = integer(e['storage_unique_rows'], 1, e['rows'])
        integer(e['operation_unique_rows'], sr, e['rows'])
        sb = integer(e['storage_unique_blocks'], 1, e['blocks'])
        integer(e['operation_unique_blocks'], sb, e['blocks'])
        integer(e['zero_blocks'], 0, e['blocks'])
        integer(e['scalar_groups'], e['rows'], e['coefficients'])
        integer(e['census_envelope_bytes'], 1, a['limits']['census_bytes'])
        seconds(e['elapsed_ms'])
        for key in totals:
            totals[key] += e[key]
    for value in report['timings'].values():
        seconds(value)
    return dict(schema='mesh-real-reuse-audit-summary-v1', audited_experts=16,
        total_model_experts=1024, complete_model_coverage=False,
        aggregation='sum of per-expert counts; no cross-expert sharing or activation weighting',
        totals=totals,
        storage_block_repetition_fraction=1-totals['storage_unique_blocks']/totals['blocks'],
        reusable_block_operation_fraction=1-totals['operation_unique_blocks']/totals['blocks'],
        scalar_grouping_reduction_fraction=1-totals['scalar_groups']/totals['coefficients'],
        experts_passing_50pct_structural_gate=sum(e['operation_unique_blocks'] <= e['blocks']//2 for e in experts),
        note='Structural opportunities only; no encoded byte savings, inference speedup or reassociation accuracy measured')


if __name__ == '__main__':
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    with args.report.open('rb') as stream:
        data = stream.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        parser.error('bounded JSON report required')
    print(json.dumps(summarize(json.loads(data)), indent=2))
