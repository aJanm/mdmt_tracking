"""Run existing inference with recorded or replayed raw detector arrays.

Arguments are cache directory, mode, evidence JSON, then the usual seeded worker
arguments. No tracker or association implementation is replaced.
"""
import atexit
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import sys

cache, mode, evidence = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
seed, repo, script = int(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6])
runtime = Path(os.environ['MDMT_RUNTIME_ROOT'])
sys.path[:0] = [str(runtime/'runtime_overlay'), str(runtime/'runtime_deps'), str(script.parent), str(repo/'demo'), str(repo), str(repo.parent)]
import numpy as np
import torch
import cv2
import mmtrack.apis as api

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
cv2.setRNGSeed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
cache.mkdir(parents=True, exist_ok=True)
context = {}
records = []
original_init, original_infer = api.init_model, api.inference_mot

def rng_signature():
    return (repr(random.getstate()), repr(np.random.get_state()),
            torch.get_rng_state().cpu().numpy().tobytes(),
            tuple(x.cpu().numpy().tobytes() for x in torch.cuda.get_rng_state_all()))

def digest_arrays(arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes(order='C'))
    return h.hexdigest()

def wrapped_init(*args, **kwargs):
    model = original_init(*args, **kwargs)
    detector = model.detector
    original_simple = detector.simple_test
    def cached_simple(*a, **kw):
        path = Path(context['image'])
        key = path.parent.name + '/' + path.stem + '.npz'
        target = cache/key
        if mode == 'record':
            if target.exists():
                raise RuntimeError('Refusing to overwrite cache '+key)
            before = rng_signature()
            value = original_simple(*a, **kw)
            if before != rng_signature():
                raise RuntimeError('Detector consumed RNG state; replay requires RNG preservation')
            if len(value)!=1 or not isinstance(value[0],list):
                raise RuntimeError('Expected one image and a list of class arrays')
            arrays=value[0]
            target.parent.mkdir(parents=True,exist_ok=True)
            np.savez(target, **{'class'+str(i):x for i,x in enumerate(arrays)})
        elif mode=='replay':
            with np.load(target,allow_pickle=False) as z:
                arrays=[z['class'+str(i)].copy() for i in range(len(z.files))]
            value=[arrays]
        else:
            raise ValueError(mode)
        records.append({'key':key,'sha256':digest_arrays(arrays),'boxes':sum(len(x) for x in arrays)})
        return value
    detector.simple_test=cached_simple
    return model

def wrapped_infer(model,img,*args,**kwargs):
    if not isinstance(img,str):
        raise TypeError('Cache requires image filenames')
    context['image']=img
    return original_infer(model,img,*args,**kwargs)

api.init_model,api.inference_mot=wrapped_init,wrapped_infer

def save_evidence():
    ordered=sorted(records,key=lambda r:r['key'])
    evidence.parent.mkdir(parents=True,exist_ok=True)
    evidence.write_text(json.dumps({'mode':mode,'seed':seed,'frames':len(ordered),
        'transcript_sha256':hashlib.sha256(json.dumps(ordered,sort_keys=True).encode()).hexdigest(),
        'records':ordered},indent=2))
atexit.register(save_evidence)
sys.argv=[str(script)]+sys.argv[7:]
runpy.run_path(str(script),run_name='__main__')
