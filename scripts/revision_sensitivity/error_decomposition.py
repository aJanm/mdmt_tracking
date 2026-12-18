"""Reproduce MOT counts and decompose missing cross-view GT pairs.

MDA counter definitions follow the benchmark evaluator. The additional GT-pair
decomposition measures box availability and identity compatibility at IoU .5.
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import statistics
import motmetrics as mm

p=argparse.ArgumentParser()
p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1],help='Directory containing demo/eval benchmark source')
p.add_argument('--mot-gt',type=Path,required=True)
p.add_argument('--mda-gt',type=Path,required=True)
p.add_argument('--runs-root',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--seeds',type=int,nargs='+',default=[0,3,4])
p.add_argument('--pairs',type=int,nargs='+',default=[56,57])
p.add_argument('--variant',default='mapa_tf-cvar')
a=p.parse_args()
spec=importlib.util.spec_from_file_location('mda',a.repo/'demo/eval/mango_eval_MDA_perImage.py')
ev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
rows=[]
for seed in a.seeds:
    root=a.runs_root/('seed{}_{}'.format(seed,a.variant))
    for pair in a.pairs:
        row=dict(seed=seed,pair=pair)
        counts=[]
        for v in (1,2):
            stem='{}-{}'.format(pair,v)
            gt=mm.io.loadtxt(str(a.mot_gt/ (stem+'.txt')),min_confidence=1)
            pred=mm.io.loadtxt(str(root/'txt'/(stem+'.txt')))
            acc=mm.utils.compare_to_groundtruth(gt,pred,'iou',distth=.5)
            s=mm.metrics.create().compute(acc,metrics=['num_objects','num_misses','num_false_positives','num_switches','mota','idf1'],name=stem).loc[stem]
            counts.append(s)
        for name in ('num_objects','num_misses','num_false_positives','num_switches'):
            row[name]=int(sum(s[name] for s in counts))
        row['fn_per_1000_gt']=1000*row['num_misses']/row['num_objects']
        for m in ('mota','idf1'): row[m+'_pct']=100*statistics.mean(s[m] for s in counts)
        g1=ev.read_gt(str(a.mda_gt/('{}-1.txt'.format(pair))),1)
        g2=ev.read_gt(str(a.mda_gt/('{}-2.txt'.format(pair))),2)
        frames=ev.assign_gt_to_frames(ev.read_result(str(root/'json/tracks'/('{}-1.json'.format(pair))),str(root/'json/tracks'/('{}-2.json'.format(pair)))),g1,g2)
        totals=dict(gt_pairs=0,pred_pairs=0,correct_pairs=0,false_pairs=0,missed_pairs=0,
                    gt_pairs_missing_box=0,gt_pairs_both_boxes_wrong_identity=0,gt_pairs_correct_identity=0)
        def overlaps(x,y):
            return ev.calIoU(x.x1,x.y1,x.x2,x.y2,y.x1,y.y1,y.x2,y.y2)>=.5
        for f in frames:
            for x in f.resultA+f.resultB+f.gtA+f.gtB: x.interIndex=-1
            RA=GA=TA=0
            for ia,x in enumerate(f.resultA):
                for ib,y in enumerate(f.resultB):
                    if x.ID==y.ID: x.interIndex=ib; y.interIndex=ia; RA+=1
            for ia,x in enumerate(f.gtA):
                for ib,y in enumerate(f.gtB):
                    if x.ID==y.ID:
                        x.interIndex=ib; y.interIndex=ia; GA+=1
                        pa=[z for z in f.resultA if overlaps(z,x)]
                        pb=[z for z in f.resultB if overlaps(z,y)]
                        if not pa or not pb: totals['gt_pairs_missing_box']+=1
                        elif any(i.ID==j.ID for i in pa for j in pb): totals['gt_pairs_correct_identity']+=1
                        else: totals['gt_pairs_both_boxes_wrong_identity']+=1
            for x in f.resultA:
                for gx in f.gtA:
                    # Preserve the official evaluator's exact pairing rule.
                    if overlaps(x,gx) and x.interIndex!=-1:
                        if overlaps(f.resultB[x.interIndex],f.gtB[gx.interIndex]): TA+=1
            for k,val in dict(gt_pairs=GA,pred_pairs=RA,correct_pairs=TA,false_pairs=RA-TA,missed_pairs=GA-TA).items(): totals[k]+=val
        assert totals['gt_pairs']==sum(totals[k] for k in ('gt_pairs_missing_box','gt_pairs_both_boxes_wrong_identity','gt_pairs_correct_identity'))
        row.update(totals)
        rows.append(row)
a.out.mkdir(parents=True,exist_ok=True)
(a.out/'per_seed.json').write_text(json.dumps(rows,indent=2))
with (a.out/'per_seed.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
means=[]
for pair in a.pairs:
    group=[r for r in rows if r['pair']==pair]
    means.append(dict(pair=pair,**{k:statistics.mean(r[k] for r in group) for k in rows[0] if k not in ('seed','pair')}))
(a.out/'means.json').write_text(json.dumps(means,indent=2))
print(json.dumps(means,indent=2))
