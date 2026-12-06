"""Command-line workflows for independent images and paired datasets."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from .model import CertTinyCDNet,load_model,save_model
from .bounds import Verifier
from .data import read_image,read_mask,center_crop,PairedDataset,split_dataset
from .training import train_epoch
from .metrics import mask_metrics

def common(p):
    p.add_argument('--scale',type=float,default=1.,help='divisor for NPY arrays; RGB images always /255')
    p.add_argument('--layout',choices=['chw','hwc'],default='chw'); p.add_argument('--crop',type=int); p.add_argument('--device',default='cpu')
def pair_args(p):
    common(p); p.add_argument('--weights',required=True); p.add_argument('--time1',required=True); p.add_argument('--time2',required=True); p.add_argument('--output',required=True)
def verify_args(p):
    p.add_argument('--epsilon',type=float,required=True); p.add_argument('--clip',type=float,nargs=2,metavar=('MIN','MAX')); p.add_argument('--method',choices=['ibp','tailtap','head','crown'],default='tailtap'); p.add_argument('--chunk-size',type=int,default=8); p.add_argument('--tolerance',type=float,default=1e-9)
def main(argv=None):
    p=argparse.ArgumentParser(prog='tailtap-cd'); sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('predict',help='nominal change mask'); pair_args(q)
    q=sub.add_parser('certify',help='bound pixel decisions'); pair_args(q); verify_args(q); q.add_argument('--positive-only',action='store_true',help='verify only nominal change pixels'); q.add_argument('--ground-truth')
    q=sub.add_parser('diagnose',help='layerwise interval width'); pair_args(q); q.add_argument('--epsilon',type=float,required=True); q.add_argument('--clip',type=float,nargs=2)
    q=sub.add_parser('train',help='train an additive-skip model'); common(q); q.add_argument('--data',required=True); q.add_argument('--output',required=True); q.add_argument('--channels',type=int,default=3); q.add_argument('--base',type=int,default=16); q.add_argument('--depth',type=int,choices=[2,3],default=2); q.add_argument('--epochs',type=int,default=10); q.add_argument('--batch-size',type=int,default=4); q.add_argument('--lr',type=float,default=1e-4); q.add_argument('--epsilon',type=float,default=5e-5); q.add_argument('--weight',type=float,default=1e-3); q.add_argument('--ibp-every',type=int,default=20); q.add_argument('--tau',type=float,default=3.); q.add_argument('--seed',type=int,default=42); q.add_argument('--clip',type=float,nargs=2)
    a=p.parse_args(argv); out=Path(a.output)
    if a.action=='train':
        if a.epochs<1 or a.batch_size<1: p.error('positive epochs and batch size required')
        torch.manual_seed(a.seed); ds=PairedDataset(a.data,a.crop,a.scale,a.layout); tr,va=split_dataset(ds,seed=a.seed)
        model=CertTinyCDNet(a.channels,a.base,a.depth).to(a.device); opt=torch.optim.Adam(model.parameters(),lr=a.lr); best=-1.; out.mkdir(parents=True,exist_ok=True); history=[]
        loader=DataLoader(tr,batch_size=a.batch_size,shuffle=True); vl=DataLoader(va,batch_size=1)
        for epoch in range(1,a.epochs+1):
            loss=train_epoch(model,loader,opt,a.device,a.epsilon,a.weight,a.ibp_every,a.tau,a.clip); model.eval(); tp=pred=gt=0
            with torch.no_grad():
                for x,y,z in vl:
                    m=model(x.to(a.device),y.to(a.device))>0; z=z.to(a.device)>0; tp+=int((m&z).sum()); pred+=int(m.sum()); gt+=int(z.sum())
            f1=2*tp/max(1,pred+gt); history.append({'epoch':epoch,'loss':loss,'validation_f1':f1}); print(history[-1]); save_model(model,out/'last.pt')
            if f1>best: best=f1; save_model(model,out/'best.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2)); (out/'split.json').write_text(json.dumps({'seed':a.seed,'train':[ds.ids[i] for i in tr.indices],'validation':[ds.ids[i] for i in va.indices]},indent=2)); return
    model=load_model(a.weights,a.device); x,y=center_crop(read_image(a.time1,a.scale,a.layout),read_image(a.time2,a.scale,a.layout),size=a.crop); x,y=x[None].to(a.device),y[None].to(a.device); out.mkdir(parents=True,exist_ok=True)
    if a.action=='predict':
        with torch.no_grad(): z=model(x,y)[0,0].cpu().numpy()
        np.save(out/'logits.npy',z); Image.fromarray((z>0).astype(np.uint8)*255).save(out/'change.png'); return
    v=Verifier(model)
    if a.action=='diagnose':
        (out/'interval_widths.json').write_text(json.dumps(v.diagnostics(x,y,a.epsilon,a.clip),indent=2)); return
    coords=None
    if a.positive_only:
        with torch.no_grad(): coords=torch.nonzero(v.model(x.to(v.dtype),y.to(v.dtype))[0,0]>0)
    r=v.certify(x,y,a.epsilon,a.method,coords,a.chunk_size,a.clip,a.tolerance)
    arrays={k:getattr(r,k).numpy() for k in ('logits','lower','upper','evaluated','certified_change','certified_no_change','unknown')}
    np.savez_compressed(out/'bounds.npz',**arrays)
    for k in ('certified_change','certified_no_change','unknown','evaluated'): Image.fromarray(arrays[k].astype(np.uint8)*255).save(out/(k+'.png'))
    gt=None
    if a.ground_truth: gt=center_crop(read_mask(a.ground_truth),size=a.crop)[0][0].numpy()
    stats=mask_metrics(arrays['certified_change'],arrays['logits']>0,gt); stats.update(epsilon=a.epsilon,method=a.method,tolerance=a.tolerance,clip=a.clip,evaluated_pixels=int(arrays['evaluated'].sum()),certified_no_change_pixels=int(arrays['certified_no_change'].sum()),unknown_pixels=int(arrays['unknown'].sum()),preprocessing={'npy_scale':a.scale,'npy_layout':a.layout,'crop':a.crop})
    (out/'summary.json').write_text(json.dumps(stats,indent=2)); print(json.dumps(stats,indent=2))

if __name__=='__main__': main()
