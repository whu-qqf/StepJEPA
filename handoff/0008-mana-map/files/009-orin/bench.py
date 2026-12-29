"""Offline, one process per backend. No ROS, sensor, navigation or motion I/O.
Supply the verified .pt or an engine built locally from the same weights.
The optional local RGB corpus is a uint8 NHWC .npy, 480x640. Never publish it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ['YOLO_AUTOINSTALL']='false'
os.environ['YOLO_OFFLINE']='true'

import cv2
import numpy as np


def stats(x):
    return dict(zip(['p50','p95','p99','max'],np.percentile(x,[50,95,99,100]).tolist()))


def data(path):
    if path:
        frames=np.load(path,allow_pickle=False,mmap_mode='r')
    else:
        import ultralytics
        bgr=cv2.imread(str(Path(ultralytics.__file__).parent/'assets'/'bus.jpg'))
        if bgr is None:
            raise ValueError('Missing local Ultralytics bus.jpg')
        frames=np.stack([cv2.resize(bgr,(640,480))[:,:,::-1],np.zeros((480,640,3),np.uint8)])
    if frames.ndim!=4 or frames.dtype!=np.uint8 or frames.shape[1:]!=(480,640,3) or not len(frames):
        raise ValueError('Expected uint8 N x 480 x 640 x 3 RGB')
    return frames


def measure(args):
    import torch
    import ultralytics
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError('Requires an available CUDA device')
    trt=args.mode.startswith('trt')
    half=args.mode.endswith('16')
    model_hash=hashlib.sha256(args.model.read_bytes()).hexdigest()
    if trt:
        if args.model.suffix!='.engine':
            raise ValueError('Supply locally built .engine')
    elif model_hash!='1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3':
        raise ValueError('Wrong PyTorch weights')
    if args.out.exists() or args.runs<1 or args.warmup<1:
        raise ValueError('Use a new output directory and positive counts')
    frames=data(args.rgb)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model=YOLO(str(args.model),task='segment')
    def predict(rgb):
        t=time.perf_counter()
        result=model.predict(source=np.ascontiguousarray(rgb[:,:,::-1]),imgsz=(480,640),
            rect=False,batch=1,device='0',quantize=16 if half else None,classes=[0],
            conf=.25,iou=.45,max_det=20,retina_masks=True,verbose=False)[0]
        if result.masks is None:
            if result.boxes is not None and len(result.boxes):
                raise ValueError('Missing masks')
            mask=np.zeros((480,640),dtype=bool)
        else:
            mask=result.masks.data.bool().any(dim=0).cpu().numpy()
        binary=(mask>=.5).astype(np.float32)
        torch.cuda.synchronize()
        cost=(time.perf_counter()-t)*1000
        if binary.shape!=(480,640):
            raise ValueError('Wrong mask geometry')
        return cost,binary
    for i in range(args.warmup):
        predict(frames[i%len(frames)])
    input_half=bool(model.predictor.model.fp16)
    if not trt and input_half!=half:
        raise ValueError('PyTorch precision mismatch')
    n=min(len(frames),args.runs)
    digest=hashlib.sha256()
    packed=np.empty((n,480*640//8),np.uint8)
    costs=[]
    for i in range(args.runs):
        j=i%n
        rgb=frames[j]
        if i<n:
            digest.update(rgb.tobytes())
        cost,binary=predict(rgb)
        costs.append(cost)
        if i<n:
            packed[j]=np.packbits(binary.astype(bool))
    result=dict(mode=args.mode,device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
                ultralytics=ultralytics.__version__,model_sha256=model_hash,half_input=input_half,
                corpus='local RGB' if args.rgb else 'bus and black smoke only',
                unique_indices=n,input_sha256=digest.hexdigest(),warmup=args.warmup,runs=args.runs,
                predict_ms=stats(costs),foreground_frames=int(packed.any(axis=1).sum()))
    if args.reference:
        base=json.loads((args.reference/'stats.json').read_text())
        if base['mode']!='pt32' or base['input_sha256']!=result['input_sha256']:
            raise ValueError('Reference must be pt32 on the same ordered frames')
        ref=np.load(args.reference/'local_masks.npy',allow_pickle=False,mmap_mode='r')
        if ref.shape!=packed.shape or ref.dtype!=np.uint8:
            raise ValueError('Reference geometry')
        iou=[]
        empty=lost=gained=0
        for x,y in zip(ref,packed):
            union=np.unpackbits(x|y).sum()
            if union:
                iou.append(float(np.unpackbits(x&y).sum()/union))
            else:
                empty+=1
            lost+=int(x.any() and not y.any())
            gained+=int(y.any() and not x.any())
        result.update(both_empty=empty,lost=lost,gained=gained,
                      nonempty_iou_min_p05_p50=np.percentile(iou,[0,5,50]).tolist() if iou else None)
    args.out.mkdir(mode=0o700)
    np.save(args.out/'local_masks.npy',packed,allow_pickle=False)
    (args.out/'stats.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['pt32','pt16','trt32','trt16'])
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--rgb',type=Path)
    p.add_argument('--warmup',type=int,default=50)
    p.add_argument('--runs',type=int,default=500)
    measure(p.parse_args())
