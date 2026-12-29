"""Extract only example photos from a local scikit-image 0.24 wheel. No package install."""
from pathlib import Path
import cv2,hashlib,json,zipfile,numpy as np,ultralytics
cv2.setNumThreads(1)
wheel=next(Path('.').glob('scikit_image-0.24.0-*.whl'))
assets=Path(ultralytics.__file__).parent/'assets'
pics={}
for name in ['bus','zidane']:
    pics[name]=cv2.imread(str(assets/(name+'.jpg')))
with zipfile.ZipFile(wheel) as z:
    for name in 'astronaut camera brick grass gravel coffee rocket'.split():
        data=z.read('skimage/data/'+name+('.jpg' if name=='rocket' else '.png'))
        pics[name]=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
rng=np.random.default_rng(729)
out=np.lib.format.open_memmap('rgb.npy','w+',np.uint8,(500,480,640,3))
meta=[]
for i in range(500):
    j,g=divmod(i,5)
    group=['bus','zidane','solo','occlusion','background'][g]
    name=['bus','zidane',['astronaut','camera'][j%2],['bus','zidane','astronaut','camera'][j%4],['brick','grass','gravel','coffee','rocket'][j%5]][g]
    im=cv2.resize(pics[name],(640,480))
    t=cv2.getRotationMatrix2D((320,240),rng.uniform(-10,10),rng.uniform(.81,1.19))
    t[:,2]+=rng.uniform(-50,50,2)
    im=cv2.warpAffine(im,t,(640,480),borderMode=cv2.BORDER_REPLICATE)
    im=np.clip(im.astype('f4')*rng.uniform(.65,1.22)+rng.uniform(-15,15),0,255).astype('u1')
    box=None
    if group=='occlusion':
        w,h=int(rng.integers(100,420)),int(rng.integers(130,471))
        x,y=int(rng.integers(0,641-w)),int(rng.integers(0,481-h))
        box=[x,y,x+w,y+h]
        im[y:y+h,x:x+w]=rng.integers(0,255,3)
    out[i]=im[:,:,::-1]
    meta.append(dict(group=group,source=name,box=box))
assert len(set(hashlib.sha256(i).digest() for i in out))==500
print(hashlib.sha256(out).hexdigest())
Path('meta.json').write_text(json.dumps(meta))
