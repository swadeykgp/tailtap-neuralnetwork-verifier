"""Dataset-free walkthrough with bundled RGB model and synthetic test inputs."""
from pathlib import Path
import argparse
import numpy as np
import torch
from PIL import Image
from tailtap_cd import load_model, Verifier, mask_metrics

p=argparse.ArgumentParser(); p.add_argument('--output',default='outputs/demo'); p.add_argument('--epsilon',type=float,default=1e-4); p.add_argument('--method',default='tailtap',choices=['tailtap','ibp','head','crown']); p.add_argument('--device',default='cpu'); args=p.parse_args()
torch.set_num_threads(min(4,torch.get_num_threads())); torch.manual_seed(42)
root=Path(__file__).resolve().parents[1]; out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
model=load_model(root/'models/rgb_base16.pt',args.device)
a=torch.rand(1,3,16,16); b=a.clone(); b[:,:,5:11,5:11]=(b[:,:,5:11,5:11]+.3).clamp(0,1)
for name,x in [('time1',a),('time2',b)]: Image.fromarray((x[0].permute(1,2,0).numpy()*255).astype('uint8')).save(out/(name+'.png'))
result=Verifier(model).certify(a,b,args.epsilon,args.method,chunk_size=8,clip=(0,1))
for name,x in [('change',result.logits>0),('certified_change',result.certified_change),('certified_no_change',result.certified_no_change),('unknown',result.unknown)]: Image.fromarray(x.numpy().astype('uint8')*255).save(out/(name+'.png'))
np.savez_compressed(out/'bounds.npz',lower=result.lower.numpy(),upper=result.upper.numpy(),logits=result.logits.numpy(),evaluated=result.evaluated.numpy())
print('Synthetic demonstration; not a benchmark.'); print(mask_metrics(result.certified_change.numpy(),(result.logits>0).numpy())); print('Outputs:',out)
