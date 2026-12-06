"""Native IBP and CROWN-style backward affine relaxation for CertTinyCDNet.

All formulas are sound in real arithmetic. Floating-point evaluation is not
an outward-rounded proof; use a positive decision tolerance and independent
validation for safety-critical deployments.
"""
from dataclasses import dataclass
from copy import deepcopy
import math
import torch
from torch.nn import functional as F
from .model import CertTinyCDNet

@dataclass
class Node:
    name: str
    op: str
    parents: tuple
    lo: torch.Tensor
    hi: torch.Tensor
    layer: object = None

class IntervalGraph:
    def __init__(self,model,lo,hi):
        self.nodes=[]; self.input=self.add('input','box',(),lo,hi)
        def block(name,idx,m):
            idx=self.conv(name+'.c1',idx,m.c1); idx=self.relu(name+'.relu1',idx)
            idx=self.conv(name+'.c2',idx,m.c2); return self.relu(name+'.relu2',idx)
        e=[block('stem',self.input,model.stem)]
        for i in range(1,model.depth+1):
            x=self.conv(f'down{i}.c',e[-1],getattr(model,f'down{i}').c); x=self.relu(f'down{i}.relu',x)
            e.append(block(f'enc{i+1}',x,getattr(model,f'enc{i+1}')))
        self.encoder=tuple(e); x=e[-1]
        for i in reversed(range(model.depth)):
            n=self.nodes[x]; x=self.add(f'up{i}.nearest','up',(x,),F.interpolate(n.lo,scale_factor=2,mode='nearest'),F.interpolate(n.hi,scale_factor=2,mode='nearest'))
            x=self.conv(f'up{i}.c',x,getattr(model,f'up{i}').c); x=self.relu(f'up{i}.relu',x)
            a,b=self.nodes[x],self.nodes[e[i]]; x=self.add(f'skip{i}','add',(x,e[i]),a.lo+b.lo,a.hi+b.hi)
            x=block(f'dec{i+1}',x,getattr(model,f'dec{i+1}'))
        self.head=x; self.output=self.conv('outc',x,model.outc)
    def add(self,name,op,parents,lo,hi,layer=None):
        self.nodes.append(Node(name,op,parents,lo,hi,layer)); return len(self.nodes)-1
    def conv(self,name,p,m):
        n=self.nodes[p]; w=m.weight; wp=w.clamp_min(0); wn=w.clamp_max(0)
        kw=dict(stride=m.stride,padding=m.padding,dilation=m.dilation,groups=m.groups)
        lo=F.conv2d(n.lo,wp,m.bias,**kw)+F.conv2d(n.hi,wn,None,**kw)
        hi=F.conv2d(n.hi,wp,m.bias,**kw)+F.conv2d(n.lo,wn,None,**kw)
        return self.add(name,'conv',(p,),lo,hi,m)
    def relu(self,name,p):
        n=self.nodes[p]; return self.add(name,'relu',(p,),n.lo.relu(),n.hi.relu())
    def affine_lower(self,coords,sign,frontier):
        """One image; batch dimension of A indexes independent output specifications."""
        n=self.nodes[self.output]; k=len(coords); H,W=n.lo.shape[-2:]
        A=n.lo.new_zeros((k,1,H,W)); A[torch.arange(k,device=A.device),0,coords[:,0],coords[:,1]]=sign
        pending={self.output:A}; bias=A.new_zeros(k)
        def push(j,a): pending[j]=pending[j]+a if j in pending else a
        def reduce(a): return a.flatten(1).sum(1)
        for j in reversed(range(len(self.nodes))):
            if j not in pending: continue
            a=pending.pop(j); node=self.nodes[j]
            if j in frontier:
                bias=bias+reduce(a.clamp_min(0)*node.lo+a.clamp_max(0)*node.hi); continue
            if node.op=='conv':
                m=node.layer; p=node.parents[0]
                if m.bias is not None: bias=bias+reduce(a*m.bias[None,:,None,None])
                # Exact adjoint of convolution, including stride and odd output sizes.
                h,w=self.nodes[p].lo.shape[-2:]; oh,ow=a.shape[-2:]
                op=(h-((oh-1)*m.stride[0]-2*m.padding[0]+m.dilation[0]*(m.kernel_size[0]-1)+1),w-((ow-1)*m.stride[1]-2*m.padding[1]+m.dilation[1]*(m.kernel_size[1]-1)+1))
                push(p,F.conv_transpose2d(a,m.weight,None,m.stride,m.padding,op,m.groups,m.dilation))
            elif node.op=='relu':
                p=node.parents[0]; lo,hi=self.nodes[p].lo,self.nodes[p].hi
                crossing=(lo<0)&(hi>0); active=lo>=0
                slope_u=torch.where(crossing,hi/(hi-lo).clamp_min(torch.finfo(hi.dtype).tiny),active.to(hi.dtype))
                intercept_u=torch.where(crossing,-lo*slope_u,torch.zeros_like(lo))
                slope_l=(active|(crossing&(hi>=-lo))).to(hi.dtype)
                ap,an=a.clamp_min(0),a.clamp_max(0)
                bias=bias+reduce(an*intercept_u); push(p,ap*slope_l+an*slope_u)
            elif node.op=='up':
                p=node.parents[0]; h,w=self.nodes[p].lo.shape[-2:]
                push(p,a.reshape(k,a.shape[1],h,2,w,2).sum((3,5)))
            elif node.op=='add':
                for p in node.parents: push(p,a)
            else: raise RuntimeError(f'unsupported operation or incomplete tap: {node.op}')
        if pending: raise RuntimeError('unprocessed coefficients')
        return bias

def input_box(a,b,epsilon,clip=None):
    if not math.isfinite(float(epsilon)) or epsilon<0: raise ValueError('epsilon must be finite and nonnegative')
    x=torch.cat((a,b),1); lo=x-epsilon; hi=x+epsilon
    if clip is not None:
        if len(clip)!=2 or not all(math.isfinite(v) for v in clip) or clip[0]>clip[1]: raise ValueError('invalid clip range')
        if (x<clip[0]).any() or (x>clip[1]).any(): raise ValueError('nominal input outside clip range')
        lo=lo.clamp(*clip); hi=hi.clamp(*clip)
    return lo,hi

def interval_bounds(model,a,b,epsilon,clip=None):
    """Differentiable full-network IBP; supports a minibatch for training."""
    model.validate_pair(a,b); g=IntervalGraph(model,*input_box(a,b,epsilon,clip)); n=g.nodes[g.output]; return n.lo,n.hi

@dataclass
class CertificationResult:
    logits: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    evaluated: torch.Tensor
    epsilon: float
    method: str
    tolerance: float
    @property
    def certified_change(self): return self.evaluated & (self.lower>self.tolerance) & (self.logits>0)
    @property
    def certified_no_change(self): return self.evaluated & (self.upper<-self.tolerance) & (self.logits<0)
    @property
    def unknown(self): return self.evaluated & ~(self.certified_change|self.certified_no_change)

class Verifier:
    """Reusable model snapshot; one image pair at a time for verification.

    Methods: ibp, tailtap (encoder feature tap), head (final feature tap),
    crown (full-network backward relaxation). Coordinates are (row, column).
    """
    def __init__(self,model,device=None,dtype=torch.float64):
        if type(model) is not CertTinyCDNet: raise TypeError('native verifier supports CertTinyCDNet only')
        if dtype not in (torch.float32,torch.float64): raise ValueError('verification requires float32 or float64')
        self.model=deepcopy(model).to(device=device or next(model.parameters()).device,dtype=dtype).eval()
        self.device=next(self.model.parameters()).device; self.dtype=dtype
        if not all(torch.isfinite(p).all() for p in self.model.parameters()): raise ValueError('non-finite model weights')
    @torch.no_grad()
    def certify(self,a,b,epsilon,method='tailtap',coordinates=None,chunk_size=8,clip=None,tolerance=1e-9):
        if method not in ('ibp','tailtap','head','crown'): raise ValueError('unknown method')
        if chunk_size<1 or not math.isfinite(tolerance) or tolerance<0: raise ValueError('invalid chunk size or tolerance')
        a,b=[x.to(self.device,self.dtype) for x in (a,b)]; self.model.validate_pair(a,b)
        if a.shape[0]!=1: raise ValueError('certify expects one pair at a time')
        logits=self.model(a,b)[0,0]; H,W=logits.shape
        if coordinates is None: coords=torch.cartesian_prod(torch.arange(H,device=self.device),torch.arange(W,device=self.device))
        else:
            coords=torch.as_tensor(coordinates,device=self.device)
            if coords.numel()==0: coords=coords.reshape(0,2).long()
            if coords.ndim!=2 or coords.shape[1]!=2 or coords.is_floating_point() and not torch.equal(coords,coords.round()): raise ValueError('coordinates must be integer (row,column) pairs')
            coords=coords.long()
            if (coords<0).any() or (coords[:,0]>=H).any() or (coords[:,1]>=W).any(): raise ValueError('coordinate outside image')
        evaluated=torch.zeros_like(logits,dtype=torch.bool); evaluated[coords[:,0],coords[:,1]]=True
        lower=torch.full_like(logits,float('nan')); upper=lower.clone()
        g=IntervalGraph(self.model,*input_box(a,b,epsilon,clip)); n=g.nodes[g.output]
        if not torch.isfinite(logits).all() or any(not torch.isfinite(v.lo).all() or not torch.isfinite(v.hi).all() or (v.lo>v.hi).any() for v in g.nodes): raise FloatingPointError('invalid interval propagation')
        rr,cc=coords[:,0],coords[:,1]; lower[rr,cc]=n.lo[0,0,rr,cc]; upper[rr,cc]=n.hi[0,0,rr,cc]
        if method!='ibp':
            frontier={'tailtap':set(g.encoder),'head':{g.head},'crown':{g.input}}[method]
            for part in coords.split(chunk_size):
                if not len(part): continue
                r,c=part[:,0],part[:,1]
                l=g.affine_lower(part,1.,frontier); u=-g.affine_lower(part,-1.,frontier)
                lower[r,c]=torch.maximum(lower[r,c],l); upper[r,c]=torch.minimum(upper[r,c],u)
        # Never classify an inconsistent or nonfinite bound as a certificate.
        if evaluated.any() and (not torch.isfinite(lower[evaluated]).all() or not torch.isfinite(upper[evaluated]).all() or (lower[evaluated]>upper[evaluated]+tolerance).any() or (lower[evaluated]>logits[evaluated]+tolerance).any() or (upper[evaluated]<logits[evaluated]-tolerance).any()): raise FloatingPointError('invalid bounds or nominal containment failure')
        return CertificationResult(logits.cpu(),lower.cpu(),upper.cpu(),evaluated.cpu(),float(epsilon),method,float(tolerance))
    @torch.no_grad()
    def diagnostics(self,a,b,epsilon,clip=None):
        a,b=[x.to(self.device,self.dtype) for x in (a,b)]; self.model.validate_pair(a,b); g=IntervalGraph(self.model,*input_box(a,b,epsilon,clip))
        return [{'layer':n.name,'mean_width':float((n.hi-n.lo).mean()),'max_width':float((n.hi-n.lo).max())} for n in g.nodes]
