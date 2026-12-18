"""Portable MDMT inference, detector-cache verification and benchmark evaluation."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True,help='Root containing test/1, test/2, and new_xml')
    p.add_argument('--mot-gt',type=Path,required=True,help='Directory of 28 MOT ground-truth txt files')
    p.add_argument('--mda-gt',type=Path,required=True,help='Directory of 28 benchmark MDA ground-truth txt files')
    p.add_argument('--checkpoint1',type=Path,required=True)
    p.add_argument('--checkpoint2',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=[0,3,4],default=0)
    p.add_argument('--variant',choices=['Full','MAPA-original','wo-CIP','wo-PMCP','wo-TSG'],default='Full')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--cache-mode',choices=['record','replay'],required=True)
    p.add_argument('--check-only',action='store_true',help='Check inputs, checkpoint hashes, resolved configs and imports')
    a=p.parse_args()
    package=Path(__file__).resolve().parent
    runtime=package/'scripts/revision_sensitivity'
    demo=package/'scripts/demo'
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.update(MDMT_RUNTIME_ROOT=str(runtime),MDMT_RUNTIME_OVERLAY=str(package/'runtime_overlay'),
               MDMT_RUNTIME_DEPS=str(package/'runtime_deps'),MDMT_CHECKPOINT1=str(a.checkpoint1.resolve()),
               MDMT_CHECKPOINT2=str(a.checkpoint2.resolve()),PYTHONHASHSEED=str(a.seed))
    env['PYTHONPATH']=os.pathsep.join([str(package/'runtime_overlay'),str(package/'runtime_deps'),str(demo),env.get('PYTHONPATH','')])
    expected=['b1f6e9507f73d1ca1acc01aabd37c6cdebdafee4245bc26f3df1d5660439d998',
              '93740dbe26f714256750902e28bfbe8fa064b463a63b9640e21a1db465d0ca9a']
    hashes=[]
    for file,want in zip([a.checkpoint1,a.checkpoint2],expected):
        h=hashlib.sha256()
        with file.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        hashes.append(h.hexdigest())
        if h.hexdigest()!=want: raise ValueError('Unexpected checkpoint '+str(file))
    for d in [a.data_root/'test/1',a.data_root/'test/2',a.data_root/'new_xml',a.mot_gt,a.mda_gt]:
        if not d.is_dir():raise FileNotFoundError(d)
    manifest={'seed':a.seed,'variant':a.variant,'checkpoint_sha256':hashes,'arguments':{k:str(v) for k,v in vars(a).items()},'commands':[]}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    if a.check_only:
        code="from mmcv import Config; from mmtrack.apis import init_model; from utils.common_patched_v2_20260121_persistfix import A_same_target_refresh_same_ID; import motmetrics; c1=Config.fromfile(%r); c2=Config.fromfile(%r); assert c1.model.detector.init_cfg.checkpoint==%r; assert c2.model.detector.init_cfg.checkpoint==%r; print('Resolved configuration and custom runtime imports verified')"%(str(package/'configs/inference/view1.py'),str(package/'configs/inference/view2.py'),str(a.checkpoint1.resolve()),str(a.checkpoint2.resolve()))
        subprocess.run([sys.executable,'-c',code],env=env,cwd=package,check=True)
        (out/'CHECK_COMPLETE').write_text('Inputs, checkpoint hashes, configurations and imports verified.\n')
        return
    script=demo/('infer_table3_mapa_base.py' if a.variant=='MAPA-original' else 'supplement_MIA_update_patched_v4_ablation_20260410.py')
    cmd=[sys.executable,str(runtime/'cache_worker.py'),str(a.cache.resolve()),a.cache_mode,str(out/'detection_identity.json'),str(a.seed),str(package),str(script),
         '--config1',str(package/'configs/inference/view1.py'),'--config2',str(package/'configs/inference/view2.py'),
         '--checkpoint1',str(a.checkpoint1.resolve()),'--checkpoint2',str(a.checkpoint2.resolve()),
         '--input',str(a.data_root.resolve()/'test/1')+'/', '--xml_dir',str(a.data_root.resolve()/'new_xml')+'/',
         '--result_dir',str(out/'json'),'--method','tracks','--device',a.device,'--skip_vis','--nms-thr','0.35']
    if a.variant!='MAPA-original':
        cmd+=['--persist-coid','--nms-before-match','--xview-iou-thr','0.25','--xview-center-thr','30','--homography-ransac-thresh','3.5','--homography-ema-alpha','0.7','--xview-match-thres','90','--supplement-thres','50','--homography-min-points','8','--homography-stride','1']
        if a.variant.startswith('wo-'):cmd+=['--disable-'+a.variant[3:].lower()]
    commands=[cmd,
        [sys.executable,str(runtime/'eval/json_2_txt_argparse_20260421.py'),'--sequences_result',str(out/'json/tracks'),'--output_dir',str(out/'txt')],
        [sys.executable,str(runtime/'eval/txttxt_test_argparse_20260421.py'),'--test_file_dir',str(out/'txt'),'--gt_file_dir',str(a.mot_gt.resolve()),'--summary_json',str(out/'mot_summary.json')],
        [sys.executable,str(runtime/'evaluate_mda_legacy.py'),'--legacy-script',str(demo/'eval/mango_eval_MDA_perImage.py'),'--json_root_dir',str(out/'json/tracks'),'--gt_dir',str(a.mda_gt.resolve()),'--csv_out',str(out/'per_image_mda.csv'),'--summary_json',str(out/'mda_summary.json')]]
    for i,cmd in enumerate(commands,1):
        manifest['commands'].append(cmd);(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
        with (out/('%d.log'%i)).open('w') as log:subprocess.run(cmd,env=env,cwd=package,stdout=log,stderr=subprocess.STDOUT,check=True)
    (out/'COMPLETE').write_text('Inference and official evaluation completed.\n')

if __name__=='__main__':main()
