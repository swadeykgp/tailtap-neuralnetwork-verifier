"""Rank trained candidate checkpoints by clean F1, sampled coverage and size."""
import argparse,json
from pathlib import Path
from tailtap_cd import load_model, evaluate_dataset, pareto_front, select_model
from tailtap_cd.data import PairedDataset
p=argparse.ArgumentParser(); p.add_argument('--data',required=True,help='held-out paired dataset'); p.add_argument('--weights',nargs='+',required=True); p.add_argument('--epsilon',type=float,required=True); p.add_argument('--max-params',type=int,required=True); p.add_argument('--probe',type=int,default=32); p.add_argument('--crop',type=int); p.add_argument('--device',default='cpu'); p.add_argument('--scale',type=float,default=1.); p.add_argument('--layout',choices=['chw','hwc'],default='chw'); p.add_argument('--output',default='outputs/selection.json'); a=p.parse_args()
ds=PairedDataset(a.data,crop=a.crop,scale=a.scale,layout=a.layout); rows=[]
for w in a.weights:
    row=evaluate_dataset(load_model(w,a.device),ds,a.epsilon,pixels_per_image=a.probe); row['weights']=str(w); rows.append(row); print(row)
valid=[r for r in rows if r['coverage'] is not None]; front=pareto_front(valid); selected=select_model(valid,a.max_params) if any(r['params']<=a.max_params for r in front) else None
out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps({'candidates':rows,'pareto_front':front,'selected':selected},indent=2)); print('Selection:',selected)
