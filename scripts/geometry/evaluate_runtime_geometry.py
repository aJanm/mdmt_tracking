#!/usr/bin/env python3
"""Evaluate logged TF-CVAR homographies offline on GT targets not used in fitting."""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_gt(path):
    frames = defaultdict(dict)
    with open(path, encoding='utf-8-sig', newline='') as f:
        for row in csv.reader(f):
            frame, identity = int(row[0]) - 1, int(row[1])
            x, y, w, h = map(float, row[2:6])
            frames[frame][identity] = np.array([x, y, x+w, y+h], dtype=float)
    return frames


def centers(boxes):
    return {k: (v[:2] + v[2:]) * .5 for k, v in boxes.items()}


def project(H, points):
    p = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H, float).T
    valid = np.isfinite(p).all(axis=1) & (np.abs(p[:, 2]) > 1e-10)
    out = np.full((len(points), 2), np.nan)
    out[valid] = p[valid, :2] / p[valid, 2:3]
    return out


def excluded_ids(gt_boxes, fit_points):
    """Exclude GT centers plausibly represented among runtime fit points."""
    c = centers(gt_boxes)
    excluded = set()
    pts = np.asarray(fit_points, float).reshape(-1, 2)
    for ident, point in c.items():
        if not len(pts):
            continue
        box = gt_boxes[ident]
        radius = max(8.0, .25 * float(np.linalg.norm(box[2:] - box[:2])))
        if np.min(np.linalg.norm(pts - point, axis=1)) <= radius:
            excluded.add(ident)
    return excluded


def rankdata(values):
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(len(order), dtype=float)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) * .5 + 1
        i = j
    return ranks


def corr(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mda-gt', type=Path, required=True)
    p.add_argument('--runtime-log', type=Path, required=True)
    p.add_argument('--mda-csv', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('Output directory already exists: ' + str(a.out))
    a.out.mkdir(parents=True)
    mda = {}
    with open(a.mda_csv, encoding='utf-8-sig', newline='') as f:
        for frame, row in enumerate(csv.DictReader(f)):
            for col, value in row.items():
                if col.startswith('seq_') and value != '':
                    mda.setdefault((int(col[4:]), frame), float(value))
    records = []
    for log in sorted(a.runtime_log.glob('*.jsonl')):
        seq = int(log.stem.split('-')[0])
        view = int(log.stem.split('-')[1])
        if view != 1:
            continue
        g1, g2 = read_gt(a.mda_gt / f'{seq}-1.txt'), read_gt(a.mda_gt / f'{seq}-2.txt')
        by_key = {}
        with open(log, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line); by_key[(r['frame'], r['direction'])] = r
        for frame in sorted(set(f for f, d in by_key)):
            if frame == 0:  # Exclude the GT-initialized first frame, consistent with the prior stress analysis.
                continue
            fwd, bwd = by_key.get((frame, 'A2B')), by_key.get((frame, 'B2A'))
            if fwd is None or bwd is None or frame not in g1 or frame not in g2:
                continue
            common = sorted(set(g1[frame]) & set(g2[frame]))
            c1, c2 = centers(g1[frame]), centers(g2[frame])
            ex = excluded_ids(g1[frame], fwd['fit_src_points']) | excluded_ids(g2[frame], fwd['fit_dst_points'])
            test = [i for i in common if i not in ex]
            if len(test) < 4:
                continue
            p1, p2 = np.array([c1[i] for i in test]), np.array([c2[i] for i in test])
            e12 = np.linalg.norm(project(fwd['H'], p1) - p2, axis=1) / math.hypot(*fwd['dst_shape_hw'])
            e21 = np.linalg.norm(project(bwd['H'], p2) - p1, axis=1) / math.hypot(*bwd['dst_shape_hw'])
            err = 50.0 * (e12 + e21)
            err = err[np.isfinite(err)]
            if len(err) < 4:
                continue
            mda_value = mda.get((seq, frame))
            if mda_value is None:
                continue
            records.append(dict(pair=seq, frame=frame, n_shared=len(common), n_heldout=len(err),
                median_error_pct=float(np.median(err)), p90_error_pct=float(np.percentile(err, 90)),
                mda=float(mda_value), fwd_source=fwd['estimator'].get('source','unknown'),
                bwd_source=bwd['estimator'].get('source','unknown'),
                fwd_inliers=fwd['estimator'].get('inliers'), bwd_inliers=bwd['estimator'].get('inliers')))
    if not records:
        raise RuntimeError('No evaluable frames. Check runtime log, GT frame indexing, and MDA CSV columns.')
    records.sort(key=lambda r: (r['pair'], r['frame']))
    with open(a.out/'runtime_geometry_frames.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    # Rank within each sequence pair so that scene-level difficulty does not define the bins.
    grouped=defaultdict(list)
    for r in records: grouped[r['pair']].append(r)
    bins=defaultdict(list)
    for pair, rows in grouped.items():
        rows.sort(key=lambda r:(r['median_error_pct'],r['frame']))
        for idx,row in enumerate(rows):
            q=(idx+.5)/len(rows)
            row['error_group']='Low' if q<=1/3 else ('Intermediate' if q<=2/3 else 'High')
            bins[row['error_group']].append(row)
    summary=[]
    for name in ('Low','Intermediate','High'):
        rows=bins[name]
        if not rows:
            continue
        pair_means=[np.mean([r['mda'] for r in grouped[pair] if r['error_group']==name]) for pair in grouped if any(r['error_group']==name for r in grouped[pair])]
        errors=[r['median_error_pct'] for r in rows]
        summary.append(dict(group=name,frames=len(rows),pairs=len(pair_means),mean_error_pct=float(np.mean(errors)),
            median_error_pct=float(np.median(errors)),mean_mda_equal_pair=float(np.mean(pair_means)),
            reuse_fraction=float(np.mean([r['fwd_source'] in ('reuse_previous','stride_reuse') or r['bwd_source'] in ('reuse_previous','stride_reuse') for r in rows]))))
    with open(a.out/'runtime_geometry_groups.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    pair_rows=[]
    for pair, rows in sorted(grouped.items()):
        bins_pair={name:[r for r in rows if r['error_group']==name] for name in ('Low','Intermediate','High')}
        vals={name:float(np.mean([r['mda'] for r in subset])) for name,subset in bins_pair.items() if subset}
        pair_rows.append(dict(pair=pair,frames=len(rows),low_mda=vals.get('Low'),
            intermediate_mda=vals.get('Intermediate'),high_mda=vals.get('High'),
            high_minus_low=(vals.get('High')-vals.get('Low')) if 'High' in vals and 'Low' in vals else None,
            spearman_within_pair=corr(rankdata(np.array([r['median_error_pct'] for r in rows])),
                                      rankdata(np.array([r['mda'] for r in rows])))))
    with open(a.out/'runtime_geometry_by_pair.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(pair_rows[0])); w.writeheader(); w.writerows(pair_rows)
    centered_e=[]; centered_m=[]; pair_spearman=[]
    for pair, rows in grouped.items():
        e=np.array([r['median_error_pct'] for r in rows],float)
        m=np.array([r['mda'] for r in rows],float)
        centered_e.extend((e-e.mean()).tolist()); centered_m.extend((m-m.mean()).tolist())
        rho=corr(rankdata(e),rankdata(m))
        if np.isfinite(rho): pair_spearman.append(rho)
    high_low=np.array([r['high_minus_low'] for r in pair_rows if r['high_minus_low'] is not None],float)
    rng=np.random.RandomState(20261125)
    boots=np.array([rng.choice(high_low,size=len(high_low),replace=True).mean() for _ in range(10000)])
    stats={'pooled_frame_pearson':corr(np.array([r['median_error_pct'] for r in records]),np.array([r['mda'] for r in records])),
        'within_pair_demeaned_pearson':corr(np.asarray(centered_e),np.asarray(centered_m)),
        'mean_within_pair_spearman':float(np.mean(pair_spearman)),
        'high_minus_low_mda_equal_pair_pp':float(np.mean(high_low)*100),
        'high_minus_low_pair_bootstrap_95ci_pp':[float(x*100) for x in np.percentile(boots,[2.5,97.5])],
        'bootstrap_unit':'sequence pair; 10000 resamples; descriptive interval, not a causal or significance claim'}
    (a.out/'association_statistics.json').write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf-8')
    (a.out/'protocol.json').write_text(json.dumps({'runtime_matrices':True,'gt_used_only_posthoc':True,
        'initialization_frame_excluded':True,
        'holdout_rule':'exclude shared GT centers within max(8 px, 25% GT-box diagonal) of any logged fit point in either view',
        'grouping':'tertiles ranked within each sequence pair; MDA averaged within pair then equally across contributing pairs',
        'n_evaluable_frames':len(records),'n_pairs':len(grouped)},indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__': main()
