"""Evaluate a model on user-supplied image pairs and optionally probe certificates."""
import time
import numpy as np
import torch
from .bounds import Verifier

@torch.no_grad()
def evaluate_dataset(model,dataset,epsilon,method='tailtap',pixels_per_image=32,seed=42,chunk_size=8,clip=None,tolerance=1e-9):
    """Global clean F1 and sampled positive-change certificate coverage.

    pixels_per_image=None verifies all clean-positive pixels. Otherwise draws
    up to that many without replacement per image. Coverage denominator is
    the number of evaluated nominal change pixels, not all image pixels.
    """
    if pixels_per_image is not None and pixels_per_image<1: raise ValueError('pixels_per_image must be positive or None')
    if not len(dataset): raise ValueError('empty dataset')
    v=Verifier(model); rng=np.random.default_rng(seed); tp=pred=gt=cert=probed=images_with_cert=0; start=time.perf_counter()
    for a,b,y in dataset:
        a,b=a[None],b[None]; z=v.model(a.to(v.device,v.dtype),b.to(v.device,v.dtype))[0,0].cpu()>0; truth=y[0].cpu()>0
        if truth.shape!=z.shape: raise ValueError('ground truth shape mismatch')
        tp+=int((z&truth).sum()); pred+=int(z.sum()); gt+=int(truth.sum()); coords=torch.nonzero(z)
        if pixels_per_image is not None and len(coords)>pixels_per_image: coords=coords[rng.choice(len(coords),pixels_per_image,replace=False)]
        if not len(coords): continue
        result=v.certify(a,b,epsilon,method,coords,chunk_size,clip,tolerance); n=int(result.certified_change.sum()); cert+=n; probed+=int(result.evaluated.sum()); images_with_cert+=int(n>0)
    return {'f1':2*tp/max(1,pred+gt),'coverage':cert/probed if probed else None,'params':sum(p.numel() for p in model.parameters()),'certified_positive_pixels':cert,'evaluated_positive_pixels':probed,'images_with_certificates':images_with_cert,'images':len(dataset),'epsilon':float(epsilon),'method':method,'pixels_per_image':pixels_per_image,'seed':seed,'elapsed_s':time.perf_counter()-start}
