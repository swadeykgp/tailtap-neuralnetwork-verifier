"""Mask diagnostics and Pareto model selection; not additional formal guarantees."""
import numpy as np

def mask_metrics(certified,clean,ground_truth=None):
    c,p=np.asarray(certified,dtype=bool),np.asarray(clean,dtype=bool)
    if c.ndim!=2 or c.shape!=p.shape: raise ValueError('expected matching 2D masks')
    seen=np.zeros_like(c); sizes=[]; H,W=c.shape
    for r,s in np.argwhere(c):
        if seen[r,s]: continue
        stack=[(int(r),int(s))]; seen[r,s]=True; n=0
        while stack:
            i,j=stack.pop(); n+=1
            for y,x in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
                if 0<=y<H and 0<=x<W and c[y,x] and not seen[y,x]: seen[y,x]=True; stack.append((y,x))
        sizes.append(n)
    result=dict(certified_pixels=int(c.sum()),fraction_all_pixels=float(c.mean()),overlap=float((c&p).sum()/max(1,p.sum())),min_component=min(sizes,default=0),components=len(sizes))
    if ground_truth is not None:
        gt=np.asarray(ground_truth,dtype=bool)
        if gt.shape!=c.shape: raise ValueError('ground truth shape mismatch')
        result['false_positive_fraction']=float((c&~gt).sum()/max(1,c.sum()))
        tp=(p&gt).sum(); result['clean_f1']=float(2*tp/max(1,p.sum()+gt.sum()))
    return result

def pareto_front(records):
    """Records require f1, coverage (maximize), params (minimize)."""
    records=list(records)
    def dominates(a,b):
        return a['f1']>=b['f1'] and a['coverage']>=b['coverage'] and a['params']<=b['params'] and (a['f1']>b['f1'] or a['coverage']>b['coverage'] or a['params']<b['params'])
    for r in records:
        if not all(np.isfinite(r[k]) for k in ('f1','coverage','params')): raise ValueError('nonfinite candidate metric')
    return [r for r in records if not any(dominates(a,r) for a in records)]

def select_model(records,max_params):
    eligible=[r for r in pareto_front(records) if r['params']<=max_params]
    if not eligible: raise ValueError('no feasible candidate')
    return max(eligible,key=lambda r:(r['f1'],r['coverage'],-r['params']))
