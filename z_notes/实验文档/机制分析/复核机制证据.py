"""Read-only reanalysis of saved stage-2 results; prints JSON, never trains.

Run on A100: python3 script.py /home/data/fangyuxuan/projects/tauch_cali
CE gain = before - after. Fold counts are descriptive, not significance tests.
"""
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(20_000_000)
root = Path(sys.argv[1])
path = root / 'experiments/full_sequence_har/formal_components/stage2_treatment_pairs.csv'
groups = defaultdict(list)
by_fold = {}
for row in csv.DictReader(path.open(encoding='utf-8-sig', newline='')):
    if row['reference_mode'] == 'formal_missing_reference':
        continue
    for probe in ('linear', 'mlp'):
        prefix = probe + '_readout_outer_test_'
        try:
            bce, ace = (float(row[s + prefix + 'ce']) for s in ('before_', 'after_'))
            bacc, aacc = (float(row[s + prefix + 'accuracy']) for s in ('before_', 'after_'))
        except (ValueError, KeyError):
            continue
        if not all(math.isfinite(v) for v in (bce, ace, bacc, aacc)):
            continue
        key = (row['dataset'], row['component_id'], row['treatment_id'], row['reference_mode'], probe)
        record = dict(fold=int(row['fold']), before_ce=bce, after_ce=ace,
                      ce_gain=bce-ace, before_accuracy=bacc, after_accuracy=aacc,
                      accuracy_gain_pp=100*(aacc-bacc),
                      support=tuple(row['common_'+s+'_ids_hash'] for s in ('train', 'val', 'test')),
                      n_test=int(row['n_common_test']))
        groups[key].append(record)
        by_fold[key + (record['fold'],)] = record

summary = []
for key, records in sorted(groups.items()):
    ds, component, treatment, reference, probe = key
    if treatment not in ('N0', 'N_z', 'N_H', 'N_B', 'N_s', 'N_static_total'):
        continue
    values = {metric: statistics.mean(r[metric] for r in records) for metric in (
        'before_ce', 'after_ce', 'ce_gain', 'before_accuracy', 'after_accuracy', 'accuracy_gain_pp')}
    summary.append(dict(dataset=ds, component=component, treatment=treatment,
                        reference=reference, probe=probe, folds=len(records),
                        n_test=sum(r['n_test'] for r in records),
                        improving=sum(r['ce_gain'] > 1e-10 for r in records),
                        worsening=sum(r['ce_gain'] < -1e-10 for r in records), **values))

contrasts = []
for ds, treatment, ca, cb in (
    ('TactileUnderPressureAction', 'N_H', 'field.full', 'field.mean'),
    ('TactileMovePortAction', 'N_H', 'load.total', 'field.full'),
    ('TactileUnderPressureAction', 'N_z', 'field.full', 'time.contact_duration_map'),
    ('TactileSelfAction', 'N_z', 'field.full', 'time.contact_duration_map'),
):
    for probe in ('linear', 'mlp'):
        aa = {r['fold']: r for key, rs in groups.items()
              if key[:3] == (ds, ca, treatment) and key[4] == probe for r in rs}
        bb = {r['fold']: r for key, rs in groups.items()
              if key[:3] == (ds, cb, treatment) and key[4] == probe for r in rs}
        common = sorted(aa.keys() & bb.keys())
        matched = [f for f in common if aa[f]['support'] == bb[f]['support']]
        gains = [aa[f]['ce_gain'] - bb[f]['ce_gain'] for f in matched]
        contrasts.append(dict(dataset=ds, treatment=treatment, component_a=ca,
                              component_b=cb, probe=probe, common_folds=len(common),
                              support_matched_folds=len(matched),
                              mean_gain_difference=statistics.mean(gains) if gains else None,
                              positive_difference_folds=sum(g > 0 for g in gains),
                              opposite_sign_folds=sum(aa[f]['ce_gain'] * bb[f]['ce_gain'] < 0 for f in matched),
                              fold_details=[dict(fold=f, a_gain=aa[f]['ce_gain'],
                                                 b_gain=bb[f]['ce_gain']) for f in matched]))

print(json.dumps(dict(source=str(path), averaging='subject-equal fold mean',
                      sign='positive CE gain means lower loss',
                      inference='descriptive; overlapping LOSO training sets; one seed',
                      summary=summary, contrasts=contrasts), ensure_ascii=False, indent=2))
