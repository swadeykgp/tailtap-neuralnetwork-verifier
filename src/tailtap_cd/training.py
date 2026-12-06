"""Certification-aware training with gradients through the live model."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .bounds import interval_bounds

def certified_loss(model,a,b,target,epsilon=5e-5,weight=1e-3,clip=None):
    if not math.isfinite(weight) or weight<0: raise ValueError('weight must be finite and nonnegative')
    logits=model(a,b)
    if target.shape!=logits.shape or not torch.isfinite(target).all() or ((target!=0)&(target!=1)).any(): raise ValueError('target must be binary N,1,H,W matching logits')
    bce=F.binary_cross_entropy_with_logits(logits,target)
    penalty=logits.sum()*0
    if weight:
        lower,_=interval_bounds(model,a,b,epsilon,clip)
        penalty=((-lower).relu()*target).sum()/target.sum().clamp_min(1)
    return bce+weight*penalty,{'bce':bce.detach(),'penalty':penalty.detach()}

@torch.no_grad()
def project_conv_l1(model,tau=3.):
    """Rescale each convolution output filter to an L1 norm at most tau."""
    if not math.isfinite(tau) or tau<=0: raise ValueError('tau must be positive and finite')
    for m in model.modules():
        if isinstance(m,nn.Conv2d):
            norm=m.weight.abs().sum((1,2,3),keepdim=True); m.weight.mul_((tau/norm.clamp_min(1e-12)).clamp_max(1))

def train_epoch(model,loader,optimizer,device='cpu',epsilon=5e-5,weight=1e-3,ibp_every=1,tau=3.,clip=None):
    if ibp_every<1: raise ValueError('ibp_every must be positive')
    model.train(); total=0.; count=0
    for i,(a,b,y) in enumerate(loader):
        a,b,y=[v.to(device=device,dtype=next(model.parameters()).dtype) for v in (a,b,y)]
        optimizer.zero_grad(set_to_none=True)
        loss,_=certified_loss(model,a,b,y,epsilon,weight if i%ibp_every==0 else 0.,clip)
        loss.backward(); optimizer.step()
        if tau is not None: project_conv_l1(model,tau)
        total+=float(loss.detach())*len(a); count+=len(a)
    if not count: raise ValueError('empty training loader')
    return total/count
