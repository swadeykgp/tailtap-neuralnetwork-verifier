"""Paired RGB or preprocessed multispectral arrays; no implicit resampling."""
from pathlib import Path
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset

def read_image(path,scale=1.,layout='chw'):
    if not np.isfinite(scale) or scale<=0: raise ValueError('scale must be positive')
    path=Path(path)
    if path.suffix.lower()=='.npy':
        x=np.load(path,allow_pickle=False)
        if x.ndim==2: x=x[None]
        elif x.ndim==3 and layout=='hwc': x=x.transpose(2,0,1)
        if x.ndim!=3: raise ValueError('NPY must have shape CHW or HWC')
        x=x.astype(np.float32)/scale
    else:
        with Image.open(path) as im: x=np.asarray(im.convert('RGB'),dtype=np.float32).transpose(2,0,1)/255.
    if not np.isfinite(x).all(): raise ValueError(f'nonfinite values: {path}')
    return torch.from_numpy(np.ascontiguousarray(x))

def read_mask(path):
    path=Path(path)
    if path.suffix.lower()=='.npy': x=np.load(path,allow_pickle=False)
    else:
        with Image.open(path) as im: x=np.asarray(im.convert('L'))
    if x.ndim!=2 or not np.isfinite(x).all(): raise ValueError('mask must be finite and 2D')
    if not np.isin(x,[0,1,255]).all(): raise ValueError('mask values must be 0/1 or 0/255')
    return torch.from_numpy((x>0).astype(np.float32))[None]

def center_crop(*arrays,size=None):
    if size is None: return arrays
    h,w=arrays[0].shape[-2:]
    if size<1 or size>min(h,w) or any(x.shape[-2:]!=(h,w) for x in arrays): raise ValueError('invalid crop or mismatched spatial dimensions')
    y,x=(h-size)//2,(w-size)//2
    return tuple(a[...,y:y+size,x:x+size] for a in arrays)

class PairedDataset(Dataset):
    """root/time1, root/time2 and root/label; matching file stems."""
    def __init__(self,root,crop=None,scale=1.,layout='chw'):
        self.root=Path(root); self.crop=crop; self.scale=scale; self.layout=layout
        def index(name):
            result={}
            for p in sorted((self.root/name).iterdir()):
                if p.suffix.lower() not in ('.png','.jpg','.jpeg','.tif','.tiff','.bmp','.npy'): continue
                if p.stem in result: raise ValueError(f'duplicate stem: {p.stem}')
                result[p.stem]=p
            return result
        self.a,self.b,self.m=map(index,('time1','time2','label')); self.ids=sorted(self.m)
        if not self.ids or set(self.a)!=set(self.m) or set(self.b)!=set(self.m): raise ValueError('expected nonempty matching file stems in all three folders')
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        k=self.ids[i]; a=read_image(self.a[k],self.scale,self.layout); b=read_image(self.b[k],self.scale,self.layout); y=read_mask(self.m[k]);
        if a.shape!=b.shape or a.shape[-2:]!=y.shape[-2:]: raise ValueError(f'unaligned sample {k}')
        return center_crop(a,b,y,size=self.crop)

def split_dataset(dataset,fraction=.8,seed=42):
    if not 0<fraction<1: raise ValueError('fraction must be between 0 and 1')
    ids=list(range(len(dataset))); random.Random(seed).shuffle(ids); cut=int(fraction*len(ids))
    if not 0<cut<len(ids): raise ValueError('split would be empty')
    return Subset(dataset,ids[:cut]),Subset(dataset,ids[cut:])
