"""Recompute Orin latency percentiles and substitution estimates. Python 3.10+, stdlib only."""
import csv
import json
import math
import sys
from pathlib import Path


def percentile(data, p):
    s = sorted(data)
    i = (len(s)-1)*p/100
    frac = i-int(i)
    return s[int(i)]*(1-frac) + s[math.ceil(i)]*frac


def stats(x):
    return dict(p50=round(percentile(x,50),4), p95=round(percentile(x,95),4),
                p99=round(percentile(x,99),4), max=round(max(x),4),
                gt120=sum(v>120 for v in x), gt200=sum(v>200 for v in x))


def summarize(path):
    with path.open(newline='',encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows)!=150 or [int(r['index']) for r in rows]!=list(range(150)):
        raise ValueError('Expected ordered paired window')
    columns = {}
    for r in rows:
        d = {k:float(v) for k,v in r.items() if k!='index'}
        d['sdk_to_receive'] = d['sdk_to_both'] - d['receive_to_both']
        d['wait'] = d['receive_to_both'] - d['processing_both']
        d['sdk_to_start_pair'] = d['sdk_to_both'] - d['pair']
        d['pair_overhead'] = d['pair'] - d['a'] - d['b']
        d['single_b_est'] = d['sdk_to_start_pair'] + d['b']
        d['single_b_non_yolo_est'] = d['single_b_est'] - d['yolo']
        if abs(d['processing_both'] - sum(d[k] for k in ('yolo','projection','transfer_fk','pair'))) > .00001:
            raise ValueError('Stage totals disagree')
        if not all(math.isfinite(x) and x>=0 for x in d.values()):
            raise ValueError('Bad latency')
        for k,v in d.items():
            columns.setdefault(k,[]).append(v)
    # Fixed additive substitution, not a deployment prediction.
    base=columns['single_b_non_yolo_est']
    scenarios={str(ms):stats([a+ms for a in base]) for ms in [20,30,40,50,60]}
    return dict(n=len(rows),units='ms',stages={k:stats(v) for k,v in columns.items()},
                estimated_single_b_if_fixed_yolo_ms=scenarios,
                fixed_yolo_budget_for_120_p95_ms=round(120-percentile(base,95),4),
                image_decision_over_401=sum(x>401 for x in columns['camera_decision']))


if __name__=='__main__':
    out=summarize(Path(__file__).with_name('timing.csv'))
    if '--verify' in sys.argv:
        expected=json.loads(Path(__file__).with_name('summary.json').read_text())['timing']
        if out!=expected:
            raise ValueError('Recomputed statistics differ')
        print('TIMING_OK')
    else:
        print(json.dumps(out,indent=2,allow_nan=False))
