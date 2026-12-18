from pathlib import Path
import argparse,json,importlib.util,numpy as np
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--mda-gt',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
spec=importlib.util.spec_from_file_location('mda',a.repo/'demo/eval/mango_eval_MDA_perImage.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
def overlap(box,g):return ev.calIoU(*box[:4],g.x1,g.y1,g.x2,g.y2)>=.5
def raw_boxes(path,thr):
 with np.load(path,allow_pickle=False) as z:
  arrays=[z[k] for k in z.files]
 boxes=np.concatenate(arrays) if arrays else np.empty((0,5))
 return boxes[boxes[:,4]>=thr]
rows=[]
for pair in [56,57]:
 frames=ev.assign_gt_to_frames(ev.read_result(str(a.runs/'seed0_Full/json/tracks'/f'{pair}-1.json'),str(a.runs/'seed0_Full/json/tracks'/f'{pair}-2.json')),ev.read_gt(str(a.mda_gt/f'{pair}-1.txt'),1),ev.read_gt(str(a.mda_gt/f'{pair}-2.txt'),2))
 files={v:sorted((a.data_root/f'test/{v}/{pair}-{v}').glob('*.jpg')) for v in [1,2]}
 for threshold in [.1,.6]:
  c=dict(pair=pair,raw_score_threshold=threshold,gt_shared_pairs=0,raw_missing=0,raw_both_tracks_missing=0,tracks_both_wrong_identity=0,correct_identity=0,raw_missing_but_tracks_recovered=0)
  for i,f in enumerate(frames):
   if i==0:continue
   ra=raw_boxes(a.runs/'detection_cache'/f'{pair}-1'/(files[1][i].stem+'.npz'),threshold)
   rb=raw_boxes(a.runs/'detection_cache'/f'{pair}-2'/(files[2][i].stem+'.npz'),threshold)
   for ga in f.gtA:
    for gb in f.gtB:
     if ga.ID!=gb.ID:continue
     c['gt_shared_pairs']+=1
     pa=[x for x in f.resultA if overlap([x.x1,x.y1,x.x2,x.y2],ga)]
     pb=[x for x in f.resultB if overlap([x.x1,x.y1,x.x2,x.y2],gb)]
     rawboth=any(overlap(x,ga) for x in ra) and any(overlap(x,gb) for x in rb)
     if pa and pb and any(x.ID==y.ID for x in pa for y in pb):
      c['correct_identity']+=1
      if not rawboth:c['raw_missing_but_tracks_recovered']+=1
     elif not pa or not pb:c['raw_both_tracks_missing' if rawboth else 'raw_missing']+=1
     else:c['tracks_both_wrong_identity']+=1
  assert c['gt_shared_pairs']==sum(c[k] for k in ['raw_missing','raw_both_tracks_missing','tracks_both_wrong_identity','correct_identity'])
  rows.append(c)
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'description':'Non-initialization frames. Shared GT targets partitioned by final-track availability, same identity, and raw detector box availability at IoU 0.5. Raw missing means missing in at least one view and still missing at track output.','rows':rows},indent=2));print(json.dumps(rows,indent=2))

